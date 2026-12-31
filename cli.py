"""Command-line interface for Face Sentinel (detect, match, pose)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2

from face_sentinel.audit_log import save_audit_log
from face_sentinel.config import (
    DetectorConfig,
    PipelineConfig,
    QualityConfig,
    RecognizerConfig,
)
from face_sentinel.detector import create_detector
from face_sentinel.pipeline import FaceSentinelPipeline
from face_sentinel.pose import HeadPoseEstimator, annotate_pose


def _load_bgr(path_str: str) -> tuple[Path, any]:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    return path, img


def _save_bgr(image_bgr, out_path_str: str) -> Path:
    out_path = Path(out_path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), image_bgr):
        raise RuntimeError(f"Failed to write output image: {out_path}")
    return out_path


def _add_detector_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=["auto", "yunet", "yolo", "retinaface"],
        default="auto",
        help="Face detector backend (default: auto -> yolo if --model set, else yunet).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional path to a custom face-trained YOLO checkpoint (e.g., best.pt).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.7,
        help="Detector confidence threshold in (0, 1] (default: 0.7).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto, cpu, cuda, or mps (default: auto).",
    )


def _cmd_detect(args: argparse.Namespace) -> int:
    img_path, img_bgr = _load_bgr(args.group)
    det_cfg = DetectorConfig(
        backend=args.backend,
        model_path=Path(args.model) if args.model else None,
        confidence=args.conf,
        device=args.device,
    )
    pipeline = FaceSentinelPipeline(PipelineConfig(detector=det_cfg))
    result = pipeline.detect_only(img_bgr)
    out_path = _save_bgr(result.annotated_bgr, args.out)

    print(f"Input:    {img_path}")
    print(f"Detector: {pipeline.detector.name}")
    print(f"Detected: {result.total_candidates} face(s)")
    for idx, face in enumerate(result.all_faces, start=1):
        print(f"  Face #{idx}: box={face.box.as_tuple()} conf={face.box.confidence:.3f}")
    print(f"Saved:    {out_path}")
    return 0


def _cmd_match(args: argparse.Namespace) -> int:
    group_path, group_bgr = _load_bgr(args.group)
    target_path, target_bgr = _load_bgr(args.target)

    cfg = PipelineConfig(
        detector=DetectorConfig(
            backend=args.backend,
            model_path=Path(args.model) if args.model else None,
            confidence=args.conf,
            device=args.device,
        ),
        quality=QualityConfig(blur_threshold=args.blur_threshold),
        recognizer=RecognizerConfig(
            match_mode=args.match_mode,
            match_threshold=args.match_threshold,
            align_backend=args.align_backend,
        ),
        target_label=args.label,
    )
    pipeline = FaceSentinelPipeline(cfg)
    result = pipeline.run(group_bgr, target_bgr)
    out_path = _save_bgr(result.annotated_bgr, args.out)

    print(f"Group:      {group_path}")
    print(f"Target:     {target_path}")
    print(f"Detector:   {pipeline.detector.name}")
    print(f"Candidates: {result.total_candidates}")
    print(f"Matches:    {len(result.matches)}")
    print(f"Blur skip:  {result.rejected_blur}")
    print(f"Mismatches: {result.rejected_mismatch}")
    print(f"Errors:     {len(result.errors)}")
    for idx, face in enumerate(result.all_faces, start=1):
        f_score = "n/a" if face.fused_score is None else f"{face.fused_score:.3f}"
        n_arc = "n/a" if face.norm_arc is None else f"{face.norm_arc:.3f}"
        n_fn = "n/a" if face.norm_face is None else f"{face.norm_face:.3f}"
        print(
            f"  Face #{idx}: status={face.status:<8} blur={face.blur_score:6.1f} "
            f"norm_arc={n_arc} norm_facenet={n_fn} fused={f_score}"
        )
    for err in result.errors:
        print(f"  ERROR: {err}", file=sys.stderr)

    print(f"Saved:      {out_path}")
    if args.log_csv:
        written = save_audit_log(result.matches, args.log_csv, label=args.label)
        if written is not None:
            print(f"Audit log:  {written}")
        else:
            print("Audit log:  no matches to log")
    return 0


def _cmd_pose(args: argparse.Namespace) -> int:
    img_path, img_bgr = _load_bgr(args.group)
    det_cfg = DetectorConfig(
        backend=args.backend,
        model_path=Path(args.model) if args.model else None,
        confidence=args.conf,
        device=args.device,
    )
    detector = create_detector(det_cfg)
    boxes = detector.detect(img_bgr)

    with HeadPoseEstimator(
        max_num_faces=args.max_faces,
        min_detection_confidence=args.pose_conf,
    ) as estimator:
        if boxes:
            poses = estimator.estimate_for_boxes(
                img_bgr, boxes, crop_padding=args.crop_padding
            )
        else:
            poses = estimator.estimate_image(img_bgr)

    annotated = annotate_pose(img_bgr, poses)
    out_path = _save_bgr(annotated, args.out)

    print(f"Input:     {img_path}")
    print(f"Detector:  {detector.name} ({len(boxes)} box(es))")
    print(f"Pose est.: {len(poses)} face(s)")
    for idx, pose in enumerate(poses, start=1):
        print(
            f"  Face #{idx}: box={pose.box.as_tuple()} "
            f"yaw={pose.yaw:+.2f}deg pitch={pose.pitch:+.2f}deg roll={pose.roll:+.2f}deg"
        )
    print(f"Saved:     {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="face-sentinel",
        description="Modular face detection, dual-core verification, and head-pose CLI.",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Enable debug/info logging."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # detect
    p_det = sub.add_parser("detect", help="Detect faces in an image.")
    p_det.add_argument("--group", required=True, help="Path to input image.")
    p_det.add_argument(
        "--out", default="outputs/detect_result.jpg", help="Output annotated image path."
    )
    _add_detector_args(p_det)
    p_det.set_defaults(func=_cmd_detect)

    # match
    p_match = sub.add_parser(
        "match", help="Find a target face in a group photo (ArcFace + FaceNet512)."
    )
    p_match.add_argument("--group", required=True, help="Path to group/crowd image.")
    p_match.add_argument("--target", required=True, help="Path to target reference face.")
    p_match.add_argument(
        "--out", default="outputs/match_result.jpg", help="Output annotated image path."
    )
    p_match.add_argument(
        "--log-csv", default=None, help="Optional CSV path to append match records."
    )
    p_match.add_argument(
        "--label", default="Target", help="Box/log label for matches (default: Target)."
    )
    p_match.add_argument(
        "--blur-threshold",
        type=float,
        default=25.0,
        help="Minimum Laplacian variance on normalized 128x128 face crop (default: 25.0).",
    )
    p_match.add_argument(
        "--match-mode",
        choices=["threshold", "best_match"],
        default="threshold",
        help="Decision policy: threshold (default) or capped best_match.",
    )
    p_match.add_argument(
        "--match-threshold",
        type=float,
        default=1.0,
        help="Normalized fusion cutoff (<= 1.0 matches within model thresholds).",
    )
    p_match.add_argument(
        "--align-backend",
        default="yunet",
        help="DeepFace alignment backend (default: yunet; critical for ArcFace accuracy).",
    )
    _add_detector_args(p_match)
    p_match.set_defaults(func=_cmd_match)

    # pose
    p_pose = sub.add_parser(
        "pose", help="Estimate head pose (yaw/pitch/roll) using MediaPipe FaceLandmarker."
    )
    p_pose.add_argument("--group", required=True, help="Path to input image.")
    p_pose.add_argument(
        "--out", default="outputs/pose_result.jpg", help="Output annotated image path."
    )
    p_pose.add_argument(
        "--max-faces", type=int, default=10, help="Maximum faces for FaceLandmarker."
    )
    p_pose.add_argument(
        "--pose-conf",
        type=float,
        default=0.3,
        help="FaceLandmarker min detection confidence (default: 0.3).",
    )
    p_pose.add_argument(
        "--crop-padding",
        type=float,
        default=0.35,
        help="Padding ratio around detected boxes for crop-based pose (default: 0.35).",
    )
    _add_detector_args(p_pose)
    p_pose.set_defaults(func=_cmd_pose)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s | %(name)s | %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
