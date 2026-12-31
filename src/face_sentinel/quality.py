"""Scale-normalized image quality (blur) assessment for face crops."""

from __future__ import annotations

import cv2
import numpy as np

from face_sentinel.config import QualityConfig


def assess_blur(
    face_crop_bgr: np.ndarray, config: QualityConfig | None = None
) -> tuple[bool, float]:
    """Compute Laplacian-variance sharpness on a size-normalized grayscale face crop.

    Returns:
        (is_usable, blur_score) where is_usable is True if blur_score >= threshold.
    """
    cfg = config or QualityConfig()
    if face_crop_bgr is None or face_crop_bgr.size == 0:
        return False, 0.0
    h, w = face_crop_bgr.shape[:2]
    if h < 4 or w < 4:
        return False, 0.0

    if face_crop_bgr.ndim == 3:
        gray = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_crop_bgr

    interp = cv2.INTER_AREA if max(h, w) > cfg.normalize_size else cv2.INTER_CUBIC
    normalized = cv2.resize(
        gray, (cfg.normalize_size, cfg.normalize_size), interpolation=interp
    )
    score = float(cv2.Laplacian(normalized, cv2.CV_64F).var())
    return score >= cfg.blur_threshold, score
