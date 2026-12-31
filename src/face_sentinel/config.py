"""Typed configuration models and shared geometry utilities."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "face_sentinel"

DetectorBackend = Literal["auto", "yunet", "yolo", "retinaface"]
MatchMode = Literal["threshold", "best_match"]


def get_cache_dir() -> Path:
    """Return the local cache directory (overridable via FACE_SENTINEL_CACHE_DIR)."""
    env_dir = os.environ.get("FACE_SENTINEL_CACHE_DIR")
    cache_dir = Path(env_dir) if env_dir else DEFAULT_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def detect_device(requested: str = "auto") -> str:
    """Resolve compute device ('cuda', 'mps', or 'cpu')."""
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def ultralytics_device(requested: str = "auto") -> str:
    """Map device string to Ultralytics format ('0', 'mps', or 'cpu')."""
    dev = detect_device(requested)
    return "0" if dev == "cuda" else dev


@dataclass(frozen=True)
class FaceBox:
    """Axis-aligned pixel bounding box (x1, y1, x2, y2)."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float = 1.0

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    def clamp(self, img_w: int, img_h: int) -> FaceBox:
        """Clamp coordinates safely into [0, img_w] x [0, img_h]."""
        x1 = max(0, min(int(self.x1), img_w))
        y1 = max(0, min(int(self.y1), img_h))
        x2 = max(x1, min(int(self.x2), img_w))
        y2 = max(y1, min(int(self.y2), img_h))
        return FaceBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=float(self.confidence))

    def pad(self, ratio: float, img_w: int, img_h: int) -> FaceBox:
        """Expand the box proportionally on each side and clamp to image bounds."""
        if ratio < 0:
            raise ValueError(f"padding ratio must be >= 0, got {ratio}")
        dx = int(round(self.width * ratio))
        dy = int(round(self.height * ratio))
        return FaceBox(
            x1=self.x1 - dx,
            y1=self.y1 - dy,
            x2=self.x2 + dx,
            y2=self.y2 + dy,
            confidence=self.confidence,
        ).clamp(img_w, img_h)


@dataclass
class DetectorConfig:
    backend: DetectorBackend = "auto"
    model_path: Path | None = None
    confidence: float = 0.7
    nms_threshold: float = 0.3
    min_face_size: int = 24
    crop_padding: float = 0.25
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.model_path is not None:
            self.model_path = Path(self.model_path)
        if not (0.0 < self.confidence <= 1.0):
            raise ValueError(f"confidence must be in (0, 1], got {self.confidence}")
        if not (0.0 <= self.nms_threshold <= 1.0):
            raise ValueError(
                f"nms_threshold must be in [0, 1], got {self.nms_threshold}"
            )
        if self.min_face_size < 1:
            raise ValueError(f"min_face_size must be >= 1, got {self.min_face_size}")
        if not (0.0 <= self.crop_padding <= 1.0):
            raise ValueError(
                f"crop_padding must be in [0, 1], got {self.crop_padding}"
            )


@dataclass
class QualityConfig:
    blur_threshold: float = 40.0
    normalize_size: int = 128

    def __post_init__(self) -> None:
        if self.blur_threshold < 0.0:
            raise ValueError(
                f"blur_threshold must be >= 0, got {self.blur_threshold}"
            )
        if self.normalize_size < 16:
            raise ValueError(
                f"normalize_size must be >= 16, got {self.normalize_size}"
            )


@dataclass
class RecognizerConfig:
    """Configuration for threshold-normalized dual-core (ArcFace + FaceNet512) matching."""

    arcface_weight: float = 0.6
    facenet_weight: float = 0.4
    # DeepFace default cosine distance thresholds:
    #   ArcFace: 0.68, Facenet512: 0.30
    arcface_threshold: float = 0.68
    facenet_threshold: float = 0.30
    # Normalized fusion cutoff: <= 1.0 means weighted average is at/below threshold.
    match_threshold: float = 1.0
    match_mode: MatchMode = "threshold"
    # Safety cap in best_match mode so completely unrelated faces are never flagged.
    best_match_max_score: float = 1.15
    enforce_target_detection: bool = True
    # Face alignment backend passed to DeepFace.represent().
    # Critical: ArcFace collapses without 5-point eye alignment!
    align_backend: str = "yunet"

    def __post_init__(self) -> None:
        if self.arcface_weight < 0 or self.facenet_weight < 0:
            raise ValueError("Model weights must be non-negative.")
        total = self.arcface_weight + self.facenet_weight
        if total <= 0:
            raise ValueError("Sum of model weights must be > 0.")
        self.arcface_weight = self.arcface_weight / total
        self.facenet_weight = self.facenet_weight / total
        if self.arcface_threshold <= 0 or self.facenet_threshold <= 0:
            raise ValueError("Model cosine thresholds must be > 0.")
        if self.match_threshold <= 0:
            raise ValueError("match_threshold must be > 0.")
        if self.best_match_max_score <= 0:
            raise ValueError("best_match_max_score must be > 0.")
        if self.match_mode not in ("threshold", "best_match"):
            raise ValueError(f"Unknown match_mode: {self.match_mode}")


@dataclass
class PipelineConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    recognizer: RecognizerConfig = field(default_factory=RecognizerConfig)
    max_image_width: int = 1280
    target_label: str = "Target"
    other_label: str = "Other"
    blur_label: str = "Low Quality"

    def __post_init__(self) -> None:
        if self.max_image_width < 64:
            raise ValueError(
                f"max_image_width must be >= 64, got {self.max_image_width}"
            )
