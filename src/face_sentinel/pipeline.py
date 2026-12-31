"""End-to-end Sentinel pipeline orchestrating detection, quality gate, matching, and annotation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from face_sentinel.config import FaceBox, PipelineConfig
from face_sentinel.detector import FaceDetector, create_detector
from face_sentinel.quality import assess_blur
from face_sentinel.recognizer import DualCoreRecognizer

logger = logging.getLogger(__name__)

# Consistent BGR color palette
COLOR_TARGET = (0, 200, 0)    # Green
COLOR_OTHER = (0, 0, 220)     # Red
COLOR_BLUR = (0, 215, 255)    # Yellow

FaceStatus = Literal["match", "mismatch", "blur", "error"]


@dataclass(frozen=True)
class FaceMatchResult:
    box: FaceBox
    padded_box: FaceBox
    status: FaceStatus
    blur_score: float = 0.0
    dist_arc: float | None = None
    dist_face: float | None = None
    norm_arc: float | None = None
    norm_face: float | None = None
    fused_score: float | None = None
    error: str | None = None


@dataclass
class PipelineResult:
    annotated_bgr: np.ndarray
    total_candidates: int = 0
    matches: list[FaceMatchResult] = field(default_factory=list)
    all_faces: list[FaceMatchResult] = field(default_factory=list)
    rejected_blur: int = 0
    rejected_mismatch: int = 0
    errors: list[str] = field(default_factory=list)
    image_scale: float = 1.0


def _resize_if_large(image_bgr: np.ndarray, max_width: int) -> tuple[np.ndarray, float]:
    h, w = image_bgr.shape[:2]
    if w <= max_width:
        return image_bgr.copy(), 1.0
    scale = max_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image_bgr, (max_width, new_h), interpolation=cv2.INTER_AREA), scale


def _draw_label(
    canvas: np.ndarray,
    box: FaceBox,
    text: str,
    color: tuple[int, int, int],
    *,
    thickness: int = 3,
) -> None:
    cv2.rectangle(canvas, (box.x1, box.y1), (box.x2, box.y2), color, thickness)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    text_thick = 2
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, text_thick)
    top_y = box.y1 - th - baseline - 8
    if top_y < 0:
        top_y = box.y2
    cv2.rectangle(
        canvas,
        (box.x1, top_y),
        (box.x1 + tw + 10, top_y + th + baseline + 8),
        color,
        -1,
    )
    cv2.putText(
        canvas,
        text,
        (box.x1 + 5, top_y + th + 4),
        font,
        font_scale,
        (255, 255, 255),
        text_thick,
        cv2.LINE_AA,
    )


class FaceSentinelPipeline:
    """Modular, immutable-input face detection and verification pipeline."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        detector: FaceDetector | None = None,
        recognizer: DualCoreRecognizer | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self._detector = detector
        self._recognizer = recognizer

    @property
    def detector(self) -> FaceDetector:
        if self._detector is None:
            self._detector = create_detector(self.config.detector)
        return self._detector

    @property
    def recognizer(self) -> DualCoreRecognizer:
        if self._recognizer is None:
            self._recognizer = DualCoreRecognizer(self.config.recognizer)
        return self._recognizer

    def detect_only(self, image_bgr: np.ndarray) -> PipelineResult:
        """Run face detection without recognition and return an annotated copy."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")
        original_bgr, scale = _resize_if_large(image_bgr, self.config.max_image_width)
        annotated = original_bgr.copy()
        h, w = original_bgr.shape[:2]

        boxes = self.detector.detect(original_bgr)
        all_faces: list[FaceMatchResult] = []
        for idx, box in enumerate(boxes, start=1):
            padded = box.pad(self.config.detector.crop_padding, w, h)
            _draw_label(
                annotated,
                box,
                f"Face #{idx} ({box.confidence:.2f})",
                COLOR_TARGET,
                thickness=2,
            )
            all_faces.append(
                FaceMatchResult(box=box, padded_box=padded, status="match")
            )

        return PipelineResult(
            annotated_bgr=annotated,
            total_candidates=len(boxes),
            matches=all_faces,
            all_faces=all_faces,
            image_scale=scale,
        )

    def run(self, group_bgr: np.ndarray, target_bgr: np.ndarray) -> PipelineResult:
        """Run full detect -> blur check -> dual-core normalized match pipeline.

        Inputs are strictly BGR NumPy arrays and are never mutated in-place.
        """
        if group_bgr is None or group_bgr.size == 0:
            raise ValueError("Group image is empty.")
        if target_bgr is None or target_bgr.size == 0:
            raise ValueError("Target image is empty.")

        original_bgr, scale = _resize_if_large(group_bgr, self.config.max_image_width)
        annotated = original_bgr.copy()
        h, w = original_bgr.shape[:2]

        # 1. Compute target embedding ONCE.
        target_emb = self.recognizer.compute_target_embedding(
            target_bgr,
            detector=self.detector,
            crop_padding=self.config.detector.crop_padding,
        )

        # 2. Detect all faces on immutable resized image.
        boxes = self.detector.detect(original_bgr)
        evaluated: list[FaceMatchResult] = []
        errors: list[str] = []
        rejected_blur = 0

        for idx, box in enumerate(boxes, start=1):
            padded = box.pad(self.config.detector.crop_padding, w, h)
            # Always crop from original_bgr — NEVER from annotated!
            crop_bgr = original_bgr[padded.y1 : padded.y2, padded.x1 : padded.x2]
            if crop_bgr.size == 0:
                continue

            is_usable, blur_score = assess_blur(crop_bgr, self.config.quality)
            if not is_usable:
                rejected_blur += 1
                evaluated.append(
                    FaceMatchResult(
                        box=box,
                        padded_box=padded,
                        status="blur",
                        blur_score=blur_score,
                    )
                )
                continue

            try:
                cand_emb = self.recognizer.extract_embedding(
                    crop_bgr,
                    detector_backend=self.config.recognizer.align_backend,
                    enforce_detection=False,
                    align=True,
                )
                score = self.recognizer.compare(target_emb, cand_emb)
                evaluated.append(
                    FaceMatchResult(
                        box=box,
                        padded_box=padded,
                        status="mismatch",  # finalized below
                        blur_score=blur_score,
                        dist_arc=score.dist_arc,
                        dist_face=score.dist_face,
                        norm_arc=score.norm_arc,
                        norm_face=score.norm_face,
                        fused_score=score.fused_score,
                    )
                )
            except Exception as exc:
                msg = f"Face #{idx} verification failed: {exc}"
                logger.exception(msg)
                errors.append(msg)
                evaluated.append(
                    FaceMatchResult(
                        box=box,
                        padded_box=padded,
                        status="error",
                        blur_score=blur_score,
                        error=str(exc),
                    )
                )

        # 3. Apply matching decision policy.
        scored = [r for r in evaluated if r.fused_score is not None]
        best_idx: int | None = None
        if self.config.recognizer.match_mode == "best_match" and scored:
            best_cand = min(scored, key=lambda r: r.fused_score or float("inf"))
            if (
                best_cand.fused_score is not None
                and best_cand.fused_score <= self.config.recognizer.best_match_max_score
            ):
                best_idx = id(best_cand)

        final_faces: list[FaceMatchResult] = []
        matches: list[FaceMatchResult] = []
        rejected_mismatch = 0

        for res in evaluated:
            if res.status in ("blur", "error"):
                final_faces.append(res)
                continue

            is_match = False
            if self.config.recognizer.match_mode == "threshold":
                is_match = (
                    res.fused_score is not None
                    and res.fused_score <= self.config.recognizer.match_threshold
                )
            else:
                is_match = id(res) == best_idx

            updated = FaceMatchResult(
                box=res.box,
                padded_box=res.padded_box,
                status="match" if is_match else "mismatch",
                blur_score=res.blur_score,
                dist_arc=res.dist_arc,
                dist_face=res.dist_face,
                norm_arc=res.norm_arc,
                norm_face=res.norm_face,
                fused_score=res.fused_score,
            )
            final_faces.append(updated)
            if is_match:
                matches.append(updated)
            else:
                rejected_mismatch += 1

        # 4. Draw annotations cleanly AFTER all crops have been processed.
        for res in final_faces:
            if res.status == "blur":
                cv2.rectangle(
                    annotated,
                    (res.box.x1, res.box.y1),
                    (res.box.x2, res.box.y2),
                    COLOR_BLUR,
                    2,
                )
            elif res.status == "error":
                cv2.rectangle(
                    annotated,
                    (res.box.x1, res.box.y1),
                    (res.box.x2, res.box.y2),
                    COLOR_BLUR,
                    1,
                )
            elif res.status == "mismatch":
                cv2.rectangle(
                    annotated,
                    (res.box.x1, res.box.y1),
                    (res.box.x2, res.box.y2),
                    COLOR_OTHER,
                    2,
                )
            elif res.status == "match":
                label = (
                    f"{self.config.target_label} ({res.fused_score:.2f})"
                    if res.fused_score is not None
                    else self.config.target_label
                )
                _draw_label(annotated, res.box, label, COLOR_TARGET, thickness=3)

        return PipelineResult(
            annotated_bgr=annotated,
            total_candidates=len(boxes),
            matches=matches,
            all_faces=final_faces,
            rejected_blur=rejected_blur,
            rejected_mismatch=rejected_mismatch,
            errors=errors,
            image_scale=scale,
        )
