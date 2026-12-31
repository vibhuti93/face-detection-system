"""Dual-core (ArcFace + FaceNet512) face embedding and normalized fusion matcher."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np

from face_sentinel.config import RecognizerConfig

if TYPE_CHECKING:
    from face_sentinel.detector import FaceDetector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceEmbedding:
    """Cached dual-model embedding pair for one face image."""

    arcface: np.ndarray
    facenet512: np.ndarray


@dataclass(frozen=True)
class MatchScore:
    """Raw and threshold-normalized cosine distances between two faces."""

    dist_arc: float
    dist_face: float
    norm_arc: float
    norm_face: float
    fused_score: float


def cosine_distance(vec_a: Sequence[float] | np.ndarray, vec_b: Sequence[float] | np.ndarray) -> float:
    """Compute cosine distance (1 - cos_sim), safely handling zero-norm vectors."""
    a = np.asarray(vec_a, dtype=np.float64).ravel()
    b = np.asarray(vec_b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Embedding dimension mismatch: {a.shape} vs {b.shape}")
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    sim = float(np.dot(a, b) / (norm_a * norm_b))
    # Clamp floating-point drift outside [-1, 1]
    sim = max(-1.0, min(1.0, sim))
    return 1.0 - sim


def compute_normalized_fusion(
    dist_arc: float,
    dist_face: float,
    config: RecognizerConfig | None = None,
) -> tuple[float, float, float]:
    """Normalize each model's cosine distance by its threshold, then compute weighted mean.

    Because DeepFace's default cosine thresholds differ substantially
    (ArcFace ~= 0.68, FaceNet512 ~= 0.30), raw weighted sums are biased.
    After normalization:
      - 0.0 = identical embedding
      - 1.0 = exactly on the model's decision boundary
    """
    cfg = config or RecognizerConfig()
    norm_arc = dist_arc / cfg.arcface_threshold
    norm_face = dist_face / cfg.facenet_threshold
    fused = (cfg.arcface_weight * norm_arc) + (cfg.facenet_weight * norm_face)
    return float(norm_arc), float(norm_face), float(fused)


class DualCoreRecognizer:
    """DeepFace ArcFace + FaceNet512 recognizer using strict BGR NumPy input convention."""

    def __init__(self, config: RecognizerConfig | None = None) -> None:
        self.config = config or RecognizerConfig()
        self._models_loaded = False

    def ensure_models_loaded(self) -> None:
        """Lazily build and cache ArcFace and FaceNet512 models once."""
        if self._models_loaded:
            return
        from deepface import DeepFace

        logger.info("Loading DeepFace ArcFace and FaceNet512 models...")
        DeepFace.build_model("ArcFace")
        DeepFace.build_model("Facenet512")
        self._models_loaded = True
        logger.info("DeepFace models ready.")

    def extract_embedding(
        self,
        face_bgr: np.ndarray,
        *,
        detector_backend: str | None = None,
        enforce_detection: bool = False,
        align: bool = True,
    ) -> FaceEmbedding:
        """Compute ArcFace and FaceNet512 embeddings for a BGR face image.

        Uses 5-point eye alignment (default: 'yunet') because ArcFace produces
        poorly separated embeddings on unaligned raw rectangular crops.
        """
        if face_bgr is None or face_bgr.size == 0:
            raise ValueError("Cannot extract embedding from an empty image.")
        self.ensure_models_loaded()
        from deepface import DeepFace

        backend = detector_backend if detector_backend is not None else self.config.align_backend
        arc_res = DeepFace.represent(
            img_path=face_bgr,
            model_name="ArcFace",
            detector_backend=backend,
            enforce_detection=enforce_detection,
            align=align,
        )
        face_res = DeepFace.represent(
            img_path=face_bgr,
            model_name="Facenet512",
            detector_backend=backend,
            enforce_detection=enforce_detection,
            align=align,
        )
        if not arc_res or not face_res:
            raise ValueError("DeepFace returned empty embeddings for the input face.")
        return FaceEmbedding(
            arcface=np.asarray(arc_res[0]["embedding"], dtype=np.float64),
            facenet512=np.asarray(face_res[0]["embedding"], dtype=np.float64),
        )

    def compute_target_embedding(
        self,
        target_bgr: np.ndarray,
        *,
        detector: FaceDetector | None = None,
        crop_padding: float = 0.18,
    ) -> FaceEmbedding:
        """Detect/crop the primary face from target_bgr and compute its embedding once."""
        if target_bgr is None or target_bgr.size == 0:
            raise ValueError("Target image is empty.")

        crop_bgr = target_bgr
        if detector is not None:
            boxes = detector.detect(target_bgr)
            if boxes:
                largest = max(boxes, key=lambda b: b.area)
                h, w = target_bgr.shape[:2]
                padded = largest.pad(crop_padding, w, h)
                crop_bgr = target_bgr[padded.y1 : padded.y2, padded.x1 : padded.x2]
            elif self.config.enforce_target_detection:
                raise ValueError(
                    "No face detected in the target image. "
                    "Use a clearer, front-facing target photo."
                )
            else:
                logger.warning(
                    "No face detected in target image; using full image as fallback."
                )
            return self.extract_embedding(
                crop_bgr,
                detector_backend=self.config.align_backend,
                enforce_detection=False,
                align=True,
            )

        return self.extract_embedding(
            crop_bgr,
            detector_backend=self.config.align_backend if self.config.enforce_target_detection else "skip",
            enforce_detection=self.config.enforce_target_detection,
            align=True,
        )

    def compare(self, target: FaceEmbedding, candidate: FaceEmbedding) -> MatchScore:
        """Compare two cached dual-model embeddings using normalized cosine fusion."""
        dist_arc = cosine_distance(target.arcface, candidate.arcface)
        dist_face = cosine_distance(target.facenet512, candidate.facenet512)
        norm_arc, norm_face, fused = compute_normalized_fusion(
            dist_arc, dist_face, self.config
        )
        return MatchScore(
            dist_arc=dist_arc,
            dist_face=dist_face,
            norm_arc=norm_arc,
            norm_face=norm_face,
            fused_score=fused,
        )
