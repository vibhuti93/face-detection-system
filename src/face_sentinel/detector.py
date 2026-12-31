"""Pluggable face-detection backends (YuNet default, custom YOLO-face, RetinaFace)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import requests

from face_sentinel.config import (
    DetectorConfig,
    FaceBox,
    get_cache_dir,
    ultralytics_device,
)

logger = logging.getLogger(__name__)

YUNET_MODEL_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_MIN_BYTES = 100_000


def download_file_atomic(
    url: str,
    dest: Path,
    *,
    min_bytes: int = 1024,
    timeout: int = 60,
) -> Path:
    """Download a model asset atomically into dest with basic integrity checks."""
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    logger.info("Downloading %s -> %s", url, dest)
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)
        size = tmp_path.stat().st_size
        if size < min_bytes:
            raise RuntimeError(
                f"Downloaded file {dest.name} is unexpectedly small ({size} bytes)."
            )
        tmp_path.replace(dest)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download asset from {url}: {exc}") from exc
    return dest


class FaceDetector(Protocol):
    """Protocol implemented by all face detectors."""

    name: str

    def detect(self, image_bgr: np.ndarray) -> list[FaceBox]:
        """Return detected face bounding boxes in pixel coordinates."""
        ...


class YuNetFaceDetector:
    """Fast, accurate pretrained face detector using OpenCV FaceDetectorYN (YuNet)."""

    name = "yunet"

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig(backend="yunet")
        model_path = self.config.model_path or (
            get_cache_dir() / "models" / YUNET_MODEL_NAME
        )
        if self.config.model_path is None:
            download_file_atomic(
                YUNET_MODEL_URL, model_path, min_bytes=YUNET_MIN_BYTES
            )
        elif not model_path.exists():
            raise FileNotFoundError(f"YuNet model file not found: {model_path}")

        self.model_path = model_path
        self._detector = cv2.FaceDetectorYN.create(
            model=str(self.model_path),
            config="",
            input_size=(320, 320),
            score_threshold=self.config.confidence,
            nms_threshold=self.config.nms_threshold,
            top_k=5000,
        )

    def detect(self, image_bgr: np.ndarray) -> list[FaceBox]:
        if image_bgr is None or image_bgr.size == 0:
            return []
        h, w = image_bgr.shape[:2]
        self._detector.setInputSize((w, h))
        _, raw_faces = self._detector.detect(image_bgr)
        if raw_faces is None:
            return []

        boxes: list[FaceBox] = []
        for row in raw_faces:
            x, y, bw, bh = row[0:4]
            score = float(row[14])
            box = FaceBox(
                x1=int(round(x)),
                y1=int(round(y)),
                x2=int(round(x + bw)),
                y2=int(round(y + bh)),
                confidence=score,
            ).clamp(w, h)
            if (
                box.width >= self.config.min_face_size
                and box.height >= self.config.min_face_size
            ):
                boxes.append(box)
        boxes.sort(key=lambda b: b.confidence, reverse=True)
        return boxes


class YOLOFaceDetector:
    """Face detector backed by a user-supplied YOLO face checkpoint (e.g., best.pt).

    Does NOT fall back to COCO yolov8n.pt (which detects 'person', not faces).
    Uses torch.serialization.safe_globals only if needed instead of monkey-patching
    torch.load globally.
    """

    name = "yolo"

    def __init__(self, config: DetectorConfig) -> None:
        if config.model_path is None:
            raise ValueError("YOLOFaceDetector requires config.model_path.")
        if not config.model_path.exists():
            raise FileNotFoundError(
                f"YOLO face checkpoint not found: {config.model_path}"
            )
        self.config = config
        self.device = ultralytics_device(config.device)
        self._model = self._load_model(config.model_path)
        self._validate_face_model()

    @staticmethod
    def _load_model(model_path: Path):
        import torch
        from ultralytics import YOLO

        try:
            return YOLO(str(model_path))
        except Exception as first_exc:
            # Handle PyTorch 2.6+ strict weights_only loading cleanly without
            # permanently mutating torch.load.
            err_msg = str(first_exc)
            if "weights_only" in err_msg or "Unsupported global" in err_msg:
                logger.info(
                    "Retrying checkpoint load with ultralytics safe_globals context."
                )
                try:
                    from ultralytics.nn.tasks import DetectionModel

                    with torch.serialization.safe_globals([DetectionModel]):
                        return YOLO(str(model_path))
                except Exception as retry_exc:
                    raise RuntimeError(
                        f"Could not safely load checkpoint '{model_path}': {retry_exc}. "
                        "Re-export or retrain with a current Ultralytics version."
                    ) from retry_exc
            raise RuntimeError(
                f"Failed to load YOLO checkpoint '{model_path}': {first_exc}"
            ) from first_exc

    def _validate_face_model(self) -> None:
        names = getattr(self._model, "names", {}) or {}
        if isinstance(names, dict):
            label_values = {str(v).lower() for v in names.values()}
        else:
            label_values = {str(v).lower() for v in names}
        if len(label_values) >= 50 and "person" in label_values and "face" not in label_values:
            raise ValueError(
                f"Checkpoint '{self.config.model_path}' looks like a COCO object "
                "detector (contains 'person', no 'face' class), not a face detector. "
                "Supply a face-trained best.pt or use backend='yunet'/'retinaface'."
            )

    def detect(self, image_bgr: np.ndarray) -> list[FaceBox]:
        if image_bgr is None or image_bgr.size == 0:
            return []
        h, w = image_bgr.shape[:2]
        try:
            results = self._model.predict(
                source=image_bgr,
                conf=self.config.confidence,
                device=self.device,
                verbose=False,
            )
        except AttributeError as exc:
            if "'dict' object has no attribute 'shape'" in str(exc):
                raise RuntimeError(
                    f"Checkpoint '{self.config.model_path}' produced a dict output "
                    "incompatible with this Ultralytics version. This typically happens "
                    "with legacy THU-MIG/yolov10 fork weights. Re-export the weights "
                    "to ONNX or retrain with train.py using modern Ultralytics."
                ) from exc
            raise

        boxes: list[FaceBox] = []
        if not results or results[0].boxes is None:
            return boxes

        xyxy = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        for coords, conf in zip(xyxy, confs):
            box = FaceBox(
                x1=int(round(float(coords[0]))),
                y1=int(round(float(coords[1]))),
                x2=int(round(float(coords[2]))),
                y2=int(round(float(coords[3]))),
                confidence=float(conf),
            ).clamp(w, h)
            if (
                box.width >= self.config.min_face_size
                and box.height >= self.config.min_face_size
            ):
                boxes.append(box)
        boxes.sort(key=lambda b: b.confidence, reverse=True)
        return boxes


class RetinaFaceDetector:
    """High-accuracy face detector via DeepFace's RetinaFace backend."""

    name = "retinaface"

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig(backend="retinaface")
        from deepface import DeepFace  # noqa: F401 — verify dependency eagerly

    def detect(self, image_bgr: np.ndarray) -> list[FaceBox]:
        if image_bgr is None or image_bgr.size == 0:
            return []
        from deepface import DeepFace

        h, w = image_bgr.shape[:2]
        extracted = DeepFace.extract_faces(
            img_path=image_bgr,
            detector_backend="retinaface",
            enforce_detection=False,
            align=False,
        )
        boxes: list[FaceBox] = []
        for item in extracted:
            conf = float(item.get("confidence", 0.0) or 0.0)
            if conf < self.config.confidence:
                continue
            area = item.get("facial_area") or {}
            x = int(area.get("x", 0))
            y = int(area.get("y", 0))
            bw = int(area.get("w", 0))
            bh = int(area.get("h", 0))
            box = FaceBox(x1=x, y1=y, x2=x + bw, y2=y + bh, confidence=conf).clamp(w, h)
            if (
                box.width >= self.config.min_face_size
                and box.height >= self.config.min_face_size
            ):
                boxes.append(box)
        boxes.sort(key=lambda b: b.confidence, reverse=True)
        return boxes


def create_detector(config: DetectorConfig | None = None) -> FaceDetector:
    """Instantiate the configured face detector backend."""
    cfg = config or DetectorConfig()
    backend = cfg.backend
    if backend == "auto":
        if cfg.model_path is not None:
            return YOLOFaceDetector(cfg)
        return YuNetFaceDetector(cfg)
    if backend == "yolo":
        return YOLOFaceDetector(cfg)
    if backend == "yunet":
        return YuNetFaceDetector(cfg)
    if backend == "retinaface":
        return RetinaFaceDetector(cfg)
    raise ValueError(f"Unsupported detector backend: {backend}")
