"""Real (non-mocked) Windows smoke test for Phase 1.

Downloads a real public test image with faces (Ultralytics zidane.jpg),
runs:
  1. YuNetFaceDetector (real ONNX download + inference)
  2. DualCoreRecognizer (real ArcFace + FaceNet512 weights + matching)
  3. HeadPoseEstimator (real MediaPipe Tasks FaceLandmarker .task + pose)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

from face_sentinel.config import DetectorConfig, PipelineConfig, QualityConfig, RecognizerConfig
from face_sentinel.detector import create_detector, download_file_atomic
from face_sentinel.pipeline import FaceSentinelPipeline
from face_sentinel.pose import HeadPoseEstimator

TEST_IMAGE_URL = "https://raw.githubusercontent.com/ultralytics/assets/main/im/zidane.jpg"
TEST_IMAGE_PATH = Path("outputs") / "smoke_zidane.jpg"


def main() -> int:
    print("=== Phase 1 Real Smoke Test ===")
    download_file_atomic(TEST_IMAGE_URL, TEST_IMAGE_PATH, min_bytes=10_000)
    group_bgr = cv2.imread(str(TEST_IMAGE_PATH))
    if group_bgr is None:
        raise RuntimeError(f"Failed to read downloaded test image: {TEST_IMAGE_PATH}")
    print(f"Loaded test image: {TEST_IMAGE_PATH} shape={group_bgr.shape}")

    # 1. Real YuNet face detection (default conf=0.7 rejects bokeh false positives)
    t0 = time.perf_counter()
    detector = create_detector(DetectorConfig(backend="yunet", confidence=0.7))
    boxes = detector.detect(group_bgr)
    t_det = time.perf_counter() - t0
    print(f"[YuNet] Detected {len(boxes)} face(s) in {t_det:.2f}s:")
    for i, b in enumerate(boxes, 1):
        print(f"   Face #{i}: box={b.as_tuple()} conf={b.confidence:.3f}")
    assert len(boxes) == 2, f"Expected 2 real faces in zidane.jpg at conf=0.7, got {len(boxes)}"

    # Create a target crop from the first detected face with padding
    h, w = group_bgr.shape[:2]
    target_box = boxes[0].pad(0.25, w, h)
    target_bgr = group_bgr[target_box.y1 : target_box.y2, target_box.x1 : target_box.x2].copy()

    # 2. Real Dual-Core ArcFace + FaceNet512 pipeline (with YuNet 5-point alignment)
    cfg = PipelineConfig(
        detector=DetectorConfig(backend="yunet", confidence=0.7, crop_padding=0.25),
        quality=QualityConfig(blur_threshold=20.0),
        recognizer=RecognizerConfig(
            match_mode="threshold",
            match_threshold=1.0,
            align_backend="yunet",
        ),
    )
    pipe = FaceSentinelPipeline(cfg, detector=detector)
    t1 = time.perf_counter()
    group_before = group_bgr.copy()
    result = pipe.run(group_bgr, target_bgr)
    t_pipe = time.perf_counter() - t1

    assert np.array_equal(group_bgr, group_before), "Input group image was mutated!"
    print(
        f"[Pipeline] Done in {t_pipe:.2f}s | candidates={result.total_candidates} "
        f"matches={len(result.matches)} blur={result.rejected_blur} "
        f"mismatch={result.rejected_mismatch} errors={len(result.errors)}"
    )
    for i, f in enumerate(result.all_faces, 1):
        print(
            f"   Face #{i}: status={f.status} blur={f.blur_score:.1f} "
            f"norm_arc={f.norm_arc} norm_face={f.norm_face} fused={f.fused_score}"
        )
    assert len(result.matches) >= 1, "Expected target face to match itself in group photo!"
    assert not result.errors, f"Unexpected pipeline errors: {result.errors}"

    out_match = Path("outputs") / "smoke_match_result.jpg"
    out_match.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_match), result.annotated_bgr)
    print(f"Saved annotated match image -> {out_match}")

    # 3. Real MediaPipe Tasks FaceLandmarker head pose (using detected face boxes)
    t2 = time.perf_counter()
    with HeadPoseEstimator(max_num_faces=5, min_detection_confidence=0.3) as pose_est:
        poses = pose_est.estimate_for_boxes(group_bgr, boxes, crop_padding=0.35)
    t_pose = time.perf_counter() - t2
    print(f"[HeadPose] Estimated {len(poses)} face pose(s) in {t_pose:.2f}s:")
    for i, p in enumerate(poses, 1):
        print(
            f"   Face #{i}: box={p.box.as_tuple()} "
            f"yaw={p.yaw:+.2f} pitch={p.pitch:+.2f} roll={p.roll:+.2f}"
        )
        assert np.isfinite([p.yaw, p.pitch, p.roll]).all(), "Non-finite pose angle!"
    assert len(poses) >= 1, "Expected >= 1 pose estimate in zidane.jpg!"

    print("=== ALL PHASE 1 REAL SMOKE CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
