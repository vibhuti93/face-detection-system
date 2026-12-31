"""Standalone Gradio 6 web UI for Face Sentinel (Face Matching + Head-Pose Estimation)."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import gradio as gr
import numpy as np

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
from face_sentinel.recognizer import DualCoreRecognizer

_SHARED_RECOGNIZER = DualCoreRecognizer()


def _run_face_match(
    group_rgb: np.ndarray | None,
    target_rgb: np.ndarray | None,
    detector_backend: str,
    model_path_str: str,
    det_conf: float,
    blur_thresh: float,
    match_thresh: float,
    match_mode: str,
    target_label: str,
):
    if group_rgb is None or target_rgb is None:
        return None, "Please upload both a group photo and a target photo.", None

    group_bgr = cv2.cvtColor(group_rgb, cv2.COLOR_RGB2BGR)
    target_bgr = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2BGR)

    model_path = Path(model_path_str.strip()) if model_path_str and model_path_str.strip() else None
    try:
        cfg = PipelineConfig(
            detector=DetectorConfig(
                backend=detector_backend,
                model_path=model_path,
                confidence=float(det_conf),
            ),
            quality=QualityConfig(blur_threshold=float(blur_thresh)),
            recognizer=RecognizerConfig(
                match_mode=match_mode,
                match_threshold=float(match_thresh),
                align_backend="yunet",
            ),
            target_label=(target_label or "Target").strip() or "Target",
        )
        detector = create_detector(cfg.detector)
        pipeline = FaceSentinelPipeline(
            cfg, detector=detector, recognizer=_SHARED_RECOGNIZER
        )
        result = pipeline.run(group_bgr, target_bgr)
    except Exception as exc:
        return group_rgb, f"Error: {exc}", None

    lines = [
        f"Detector: {detector.name}",
        f"Total Candidates: {result.total_candidates}",
        f"Matches (Green): {len(result.matches)}",
        f"Non-matches (Red): {result.rejected_mismatch}",
        f"Low Quality / Blurry (Yellow): {result.rejected_blur}",
        f"Errors: {len(result.errors)}",
        "",
        "Per-face breakdown:",
    ]
    for idx, face in enumerate(result.all_faces, start=1):
        fused = "n/a" if face.fused_score is None else f"{face.fused_score:.3f}"
        n_arc = "n/a" if face.norm_arc is None else f"{face.norm_arc:.3f}"
        n_fn = "n/a" if face.norm_face is None else f"{face.norm_face:.3f}"
        lines.append(
            f"  #{idx}: {face.status.upper():<8} | blur={face.blur_score:.1f} | "
            f"norm_arc={n_arc} | norm_facenet={n_fn} | fused={fused}"
        )
    if result.errors:
        lines.append("")
        lines.append("Errors:")
        lines.extend(f"  - {e}" for e in result.errors)

    csv_path: str | None = None
    if result.matches:
        fd, tmp_name = tempfile.mkstemp(prefix="face_sentinel_", suffix=".csv")
        os.close(fd)
        Path(tmp_name).unlink(missing_ok=True)
        written = save_audit_log(
            result.matches,
            output_path=tmp_name,
            label=cfg.target_label,
        )
        if written is not None:
            csv_path = str(written)

    annotated_rgb = cv2.cvtColor(result.annotated_bgr, cv2.COLOR_BGR2RGB)
    return annotated_rgb, "\n".join(lines), csv_path


def _run_head_pose(
    image_rgb: np.ndarray | None,
    detector_backend: str,
    model_path_str: str,
    det_conf: float,
    pose_conf: float,
    crop_padding: float,
    max_faces: int,
):
    if image_rgb is None:
        return None, "Please upload an image."

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    model_path = Path(model_path_str.strip()) if model_path_str and model_path_str.strip() else None
    try:
        det_cfg = DetectorConfig(
            backend=detector_backend,
            model_path=model_path,
            confidence=float(det_conf),
        )
        detector = create_detector(det_cfg)
        boxes = detector.detect(image_bgr)
        with HeadPoseEstimator(
            max_num_faces=int(max_faces),
            min_detection_confidence=float(pose_conf),
        ) as estimator:
            poses = (
                estimator.estimate_for_boxes(
                    image_bgr, boxes, crop_padding=float(crop_padding)
                )
                if boxes
                else estimator.estimate_image(image_bgr)
            )
        annotated_bgr = annotate_pose(image_bgr, poses)
    except Exception as exc:
        return image_rgb, f"Error: {exc}"

    lines = [
        f"Detector: {detector.name} ({len(boxes)} box(es))",
        f"Head Poses Estimated: {len(poses)}",
    ]
    for idx, p in enumerate(poses, start=1):
        lines.append(
            f"  #{idx}: box={p.box.as_tuple()} | "
            f"yaw={p.yaw:+.2f} deg | pitch={p.pitch:+.2f} deg | roll={p.roll:+.2f} deg"
        )
    if not poses:
        lines.append("  No frontal/landmarkable faces detected (try lowering Pose Confidence).")

    return cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), "\n".join(lines)


def build_app() -> gr.Blocks:
    """Construct the Gradio 6 Blocks interface (theme/css passed to launch())."""
    with gr.Blocks(title="Face Sentinel") as demo:
        gr.Markdown(
            "# Face Sentinel\n"
            "Modular face detection (**YuNet** / **RetinaFace** / custom YOLO `best.pt`), "
            "dual-core target verification (**ArcFace + FaceNet512** with 5-point eye alignment), "
            "and head-pose estimation (**MediaPipe Tasks FaceLandmarker**)."
        )

        with gr.Tabs():
            with gr.Tab("Face Matching"):
                with gr.Row():
                    group_in = gr.Image(label="Group Photo", type="numpy")
                    target_in = gr.Image(label="Target Reference Face", type="numpy")

                with gr.Accordion("Detection & Matching Controls", open=True):
                    with gr.Row():
                        m_backend = gr.Dropdown(
                            choices=["auto", "yunet", "retinaface", "yolo"],
                            value="auto",
                            label="Detector Backend",
                        )
                        m_model_path = gr.Textbox(
                            value="",
                            placeholder="Optional path to custom face best.pt",
                            label="Custom YOLO Model Path (optional)",
                        )
                        m_label = gr.Textbox(value="Target", label="Match Label")
                    with gr.Row():
                        m_det_conf = gr.Slider(
                            0.1, 0.99, value=0.70, step=0.05, label="Detector Confidence"
                        )
                        m_blur = gr.Slider(
                            0, 150, value=25, step=5, label="Blur Threshold (Laplacian)"
                        )
                        m_thresh = gr.Slider(
                            0.3, 1.5, value=1.0, step=0.05, label="Normalized Fusion Threshold"
                        )
                        m_mode = gr.Radio(
                            choices=["threshold", "best_match"],
                            value="threshold",
                            label="Match Mode",
                        )

                match_btn = gr.Button("Run Face Matching", variant="primary")

                with gr.Row():
                    match_img_out = gr.Image(
                        label="Annotated Output (Green=Match, Red=Other, Yellow=Blurry)",
                        type="numpy",
                    )
                    with gr.Column():
                        match_report_out = gr.Textbox(
                            label="Verification Breakdown", lines=12
                        )
                        match_csv_out = gr.File(
                            label="Download Match Audit Log (CSV)"
                        )

                match_btn.click(
                    fn=_run_face_match,
                    inputs=[
                        group_in,
                        target_in,
                        m_backend,
                        m_model_path,
                        m_det_conf,
                        m_blur,
                        m_thresh,
                        m_mode,
                        m_label,
                    ],
                    outputs=[match_img_out, match_report_out, match_csv_out],
                )

            with gr.Tab("Head Pose Estimation"):
                with gr.Row():
                    pose_in = gr.Image(label="Input Photo", type="numpy")
                    pose_img_out = gr.Image(label="Head Pose Overlay", type="numpy")

                with gr.Accordion("Pose Controls", open=True):
                    with gr.Row():
                        p_backend = gr.Dropdown(
                            choices=["auto", "yunet", "retinaface", "yolo"],
                            value="auto",
                            label="Face Box Detector",
                        )
                        p_model_path = gr.Textbox(
                            value="",
                            placeholder="Optional path to custom face best.pt",
                            label="Custom YOLO Model Path (optional)",
                        )
                    with gr.Row():
                        p_det_conf = gr.Slider(
                            0.1, 0.99, value=0.70, step=0.05, label="Detector Confidence"
                        )
                        p_pose_conf = gr.Slider(
                            0.1, 0.95, value=0.30, step=0.05, label="Pose Confidence"
                        )
                        p_pad = gr.Slider(
                            0.0, 0.8, value=0.35, step=0.05, label="Crop Padding"
                        )
                        p_max_faces = gr.Slider(
                            1, 20, value=10, step=1, label="Max Faces"
                        )

                pose_btn = gr.Button("Estimate Head Pose", variant="primary")
                pose_report_out = gr.Textbox(label="Pose Readings (degrees)", lines=8)

                pose_btn.click(
                    fn=_run_head_pose,
                    inputs=[
                        pose_in,
                        p_backend,
                        p_model_path,
                        p_det_conf,
                        p_pose_conf,
                        p_pad,
                        p_max_faces,
                    ],
                    outputs=[pose_img_out, pose_report_out],
                )

    return demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch the Face Sentinel Gradio UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860).")
    parser.add_argument(
        "--share", action="store_true", help="Create a public Gradio share link (e.g. Colab)."
    )
    args = parser.parse_args(argv)

    demo = build_app()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        theme=gr.themes.Soft(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
