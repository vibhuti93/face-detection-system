"""Unit tests for the core face_sentinel package (fast, deterministic, offline)."""

from __future__ import annotations

import csv
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from face_sentinel.audit_log import save_audit_log
from face_sentinel.config import (
    DetectorConfig,
    FaceBox,
    PipelineConfig,
    QualityConfig,
    RecognizerConfig,
)
from face_sentinel.detector import YOLOFaceDetector
from face_sentinel.pipeline import FaceMatchResult, FaceSentinelPipeline
from face_sentinel.pose import (
    FACE_3D_POINTS,
    crop_landmarks_to_full_frame,
    rotation_matrix_to_euler_deg,
    solve_head_pose_from_landmarks,
)
from face_sentinel.quality import assess_blur
from face_sentinel.recognizer import (
    DualCoreRecognizer,
    FaceEmbedding,
    compute_normalized_fusion,
    cosine_distance,
)


def _make_sharp_image(h: int = 128, w: int = 128, color: int = 200) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            if ((x // 8) + (y // 8)) % 2 == 0:
                img[y : y + 8, x : x + 8] = (color, color, color)
    return img


def test_facebox_clamp_and_pad() -> None:
    box = FaceBox(-10, -5, 110, 105, confidence=0.9).clamp(100, 100)
    assert box.as_tuple() == (0, 0, 100, 100)
    assert box.width == 100 and box.height == 100 and box.area == 10000

    inner = FaceBox(20, 20, 60, 60)
    padded = inner.pad(0.25, 100, 100)
    assert padded.as_tuple() == (10, 10, 70, 70)

    with pytest.raises(ValueError):
        inner.pad(-0.1, 100, 100)


def test_config_validation_and_weight_normalization() -> None:
    rcfg = RecognizerConfig(arcface_weight=3.0, facenet_weight=1.0)
    assert math.isclose(rcfg.arcface_weight, 0.75)
    assert math.isclose(rcfg.facenet_weight, 0.25)

    with pytest.raises(ValueError):
        RecognizerConfig(arcface_weight=0.0, facenet_weight=0.0)
    with pytest.raises(ValueError):
        RecognizerConfig(arcface_threshold=0.0)
    with pytest.raises(ValueError):
        DetectorConfig(confidence=0.0)
    with pytest.raises(ValueError):
        QualityConfig(blur_threshold=-1.0)


def test_assess_blur_sharp_vs_blurred() -> None:
    sharp = _make_sharp_image()
    blurred = cv2.GaussianBlur(sharp, (31, 31), 10)
    cfg = QualityConfig(blur_threshold=40.0)

    ok_sharp, score_sharp = assess_blur(sharp, cfg)
    ok_blur, score_blur = assess_blur(blurred, cfg)
    assert ok_sharp is True
    assert ok_blur is False
    assert score_sharp > score_blur

    ok_empty, score_empty = assess_blur(np.zeros((0, 0, 3), dtype=np.uint8), cfg)
    assert ok_empty is False and score_empty == 0.0


def test_cosine_distance_and_normalized_fusion() -> None:
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    assert math.isclose(cosine_distance(a, a), 0.0, abs_tol=1e-9)
    assert math.isclose(cosine_distance(a, b), 1.0, abs_tol=1e-9)
    assert math.isclose(cosine_distance(a, -a), 2.0, abs_tol=1e-9)
    assert cosine_distance(np.zeros(3), a) == 1.0

    with pytest.raises(ValueError):
        cosine_distance(np.zeros(3), np.zeros(4))

    cfg = RecognizerConfig(
        arcface_weight=0.6,
        facenet_weight=0.4,
        arcface_threshold=0.68,
        facenet_threshold=0.30,
    )
    n_arc, n_face, fused = compute_normalized_fusion(0.68, 0.30, cfg)
    assert math.isclose(n_arc, 1.0, rel_tol=1e-9)
    assert math.isclose(n_face, 1.0, rel_tol=1e-9)
    assert math.isclose(fused, 1.0, rel_tol=1e-9)

    n_arc2, n_face2, fused2 = compute_normalized_fusion(0.34, 0.30, cfg)
    assert math.isclose(n_arc2, 0.5, rel_tol=1e-9)
    assert math.isclose(n_face2, 1.0, rel_tol=1e-9)
    assert math.isclose(fused2, 0.7, rel_tol=1e-9)


class _StubDetector:
    name = "stub"

    def __init__(self, boxes: list[FaceBox]) -> None:
        self._boxes = boxes

    def detect(self, image_bgr: np.ndarray) -> list[FaceBox]:
        return list(self._boxes)


class _StubRecognizer(DualCoreRecognizer):
    def __init__(self, config: RecognizerConfig, vectors: list[FaceEmbedding], fail_index: int | None = None) -> None:
        super().__init__(config)
        self.target_calls = 0
        self.extract_calls = 0
        self.seen_crops: list[np.ndarray] = []
        self._vectors = vectors
        self._fail_index = fail_index

    def ensure_models_loaded(self) -> None:
        self._models_loaded = True

    def compute_target_embedding(self, target_bgr, *, detector=None, crop_padding=0.18):
        self.target_calls += 1
        return FaceEmbedding(
            arcface=np.array([1.0, 0.0]),
            facenet512=np.array([1.0, 0.0]),
        )

    def extract_embedding(self, face_bgr, *, detector_backend="skip", enforce_detection=False, align=True):
        idx = self.extract_calls
        self.extract_calls += 1
        self.seen_crops.append(face_bgr.copy())
        if self._fail_index is not None and idx == self._fail_index:
            raise RuntimeError("boom on face")
        return self._vectors[idx]


def test_pipeline_immutability_single_target_and_threshold_mode() -> None:
    group = np.zeros((200, 300, 3), dtype=np.uint8)
    # Place two overlapping sharp squares
    group[20:100, 20:100] = _make_sharp_image(80, 80, color=180)
    group[30:110, 60:140] = _make_sharp_image(80, 80, color=220)
    group_snapshot = group.copy()

    target = _make_sharp_image(100, 100, color=180)
    target_snapshot = target.copy()

    boxes = [FaceBox(20, 20, 100, 100, 0.99), FaceBox(60, 30, 140, 110, 0.95)]
    vecs = [
        FaceEmbedding(arcface=np.array([1.0, 0.0]), facenet512=np.array([1.0, 0.0])),
        FaceEmbedding(arcface=np.array([-1.0, 0.0]), facenet512=np.array([-1.0, 0.0])),
    ]
    cfg = PipelineConfig(
        detector=DetectorConfig(crop_padding=0.0),
        quality=QualityConfig(blur_threshold=10.0),
        recognizer=RecognizerConfig(match_mode="threshold", match_threshold=1.0),
    )
    rec = _StubRecognizer(cfg.recognizer, vecs)
    pipe = FaceSentinelPipeline(cfg, detector=_StubDetector(boxes), recognizer=rec)

    res = pipe.run(group, target)

    # Inputs are never mutated in place
    assert np.array_equal(group, group_snapshot)
    assert np.array_equal(target, target_snapshot)
    # Target embedding computed exactly once
    assert rec.target_calls == 1
    assert rec.extract_calls == 2
    # Each crop matches the UNMODIFIED original pixels (no drawn boxes leaking in)
    assert np.array_equal(rec.seen_crops[0], group_snapshot[20:100, 20:100])
    assert np.array_equal(rec.seen_crops[1], group_snapshot[30:110, 60:140])
    assert len(res.matches) == 1
    assert res.rejected_mismatch == 1
    assert res.errors == []


def test_pipeline_absent_target_and_error_reporting() -> None:
    group = _make_sharp_image(160, 160)
    target = _make_sharp_image(100, 100)
    boxes = [FaceBox(10, 10, 90, 90), FaceBox(70, 70, 150, 150)]
    far = FaceEmbedding(arcface=np.array([0.0, 1.0]), facenet512=np.array([0.0, 1.0]))

    cfg_thresh = PipelineConfig(
        detector=DetectorConfig(crop_padding=0.0),
        quality=QualityConfig(blur_threshold=10.0),
        recognizer=RecognizerConfig(match_mode="threshold", match_threshold=1.0),
    )
    rec = _StubRecognizer(cfg_thresh.recognizer, [far, far], fail_index=1)
    pipe = FaceSentinelPipeline(cfg_thresh, detector=_StubDetector(boxes), recognizer=rec)
    res = pipe.run(group, target)

    assert len(res.matches) == 0
    assert res.rejected_mismatch == 1
    assert len(res.errors) == 1
    assert "boom on face" in res.errors[0]

    # best_match mode with safety cap also refuses completely unrelated faces
    cfg_best = PipelineConfig(
        detector=DetectorConfig(crop_padding=0.0),
        quality=QualityConfig(blur_threshold=10.0),
        recognizer=RecognizerConfig(match_mode="best_match", best_match_max_score=1.15),
    )
    rec2 = _StubRecognizer(cfg_best.recognizer, [far, far])
    pipe2 = FaceSentinelPipeline(cfg_best, detector=_StubDetector(boxes), recognizer=rec2)
    res2 = pipe2.run(group, target)
    assert len(res2.matches) == 0


def test_audit_log_write_append_and_empty(tmp_path) -> None:
    log_path = tmp_path / "logs" / "audit.csv"
    assert save_audit_log([], log_path) is None
    assert not log_path.exists()

    hit = FaceMatchResult(
        box=FaceBox(10, 20, 50, 60),
        padded_box=FaceBox(5, 15, 55, 65),
        status="match",
        blur_score=123.4,
        norm_arc=0.4,
        norm_face=0.5,
        fused_score=0.44,
    )
    out = save_audit_log([hit], log_path)
    assert out == log_path
    save_audit_log([hit], log_path)

    with log_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["event_type"] == "MATCH_FOUND"
    assert rows[0]["bbox_x1"] == "10"


def test_pose_coordinate_and_rotation_math() -> None:
    crop_box = FaceBox(100, 50, 200, 150)
    rel = [(10.0, 20.0), (30.0, 40.0)]
    full = crop_landmarks_to_full_frame(rel, crop_box)
    assert np.allclose(full, [[110.0, 70.0], [130.0, 90.0]])

    pitch, yaw, roll = rotation_matrix_to_euler_deg(np.eye(3))
    assert abs(pitch) < 1e-6 and abs(yaw) < 1e-6 and abs(roll) < 1e-6

    # Project canonical 3D points with known camera matrix and verify solvePnP recovers zero pose
    w, h = 640, 480
    cam = np.array([[w, 0.0, w / 2.0], [0.0, w, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.array([[0.0], [0.0], [500.0]], dtype=np.float64)
    proj, _ = cv2.projectPoints(FACE_3D_POINTS, rvec, tvec, cam, np.zeros((4, 1)))
    p, y, r = solve_head_pose_from_landmarks(proj.reshape(-1, 2), (h, w))
    assert abs(p) < 2.0 and abs(y) < 2.0 and abs(r) < 2.0


def test_yolo_detector_rejects_coco_person_model(tmp_path) -> None:
    dummy = tmp_path / "yolov8n.pt"
    dummy.write_bytes(b"fake")
    det = object.__new__(YOLOFaceDetector)
    det.config = DetectorConfig(backend="yolo", model_path=dummy)
    det._model = SimpleNamespace(names={i: ("person" if i == 0 else f"cls{i}") for i in range(80)})
    with pytest.raises(ValueError, match="COCO object detector"):
        det._validate_face_model()

    # Single-class face model passes validation
    det._model = SimpleNamespace(names={0: "face"})
    det._validate_face_model()


def test_yolo_detector_translates_dict_shape_error(tmp_path) -> None:
    dummy = tmp_path / "best.pt"
    dummy.write_bytes(b"fake")
    det = object.__new__(YOLOFaceDetector)
    det.config = DetectorConfig(backend="yolo", model_path=dummy)
    det.device = "cpu"

    class _LegacyModel:
        def predict(self, **kwargs):
            raise AttributeError("'dict' object has no attribute 'shape'")

    det._model = _LegacyModel()
    with pytest.raises(RuntimeError, match="THU-MIG/yolov10"):
        det.detect(np.zeros((100, 100, 3), dtype=np.uint8))
