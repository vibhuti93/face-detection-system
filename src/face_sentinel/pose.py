"""Head-pose estimation using modern MediaPipe Tasks FaceLandmarker."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from face_sentinel.config import FaceBox, get_cache_dir
from face_sentinel.detector import download_file_atomic

logger = logging.getLogger(__name__)

FACE_LANDMARKER_NAME = "face_landmarker.task"
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
FACE_LANDMARKER_MIN_BYTES = 1_000_000

# Canonical 3D reference model points for PnP fallback helper (nose, chin, eyes, mouth).
FACE_3D_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),        # Nose tip
        (0.0, -63.6, -12.5),    # Chin
        (-43.3, 32.7, -26.0),   # Left eye outer corner
        (43.3, 32.7, -26.0),    # Right eye outer corner
        (-28.9, -28.9, -24.0),  # Left mouth corner
        (28.9, -28.9, -24.0),   # Right mouth corner
    ],
    dtype=np.float64,
)
FACE_LM_INDICES = (1, 152, 33, 263, 61, 291)


@dataclass(frozen=True)
class HeadPoseResult:
    """Estimated head orientation in degrees for one detected face."""

    box: FaceBox
    yaw: float
    pitch: float
    roll: float
    landmarks_xy: np.ndarray | None = None


def crop_landmarks_to_full_frame(
    landmarks_xy: Sequence[tuple[float, float]] | np.ndarray,
    crop_box: FaceBox,
) -> np.ndarray:
    """Map crop-relative (x, y) pixel landmarks back into full-frame pixel coordinates.

    Fixes the original Cell 43 bug where crop-relative landmarks were passed to
    cv2.solvePnP alongside a full-frame camera matrix.
    """
    pts = np.asarray(landmarks_xy, dtype=np.float64).reshape(-1, 2).copy()
    pts[:, 0] += float(crop_box.x1)
    pts[:, 1] += float(crop_box.y1)
    return pts


def rotation_matrix_to_euler_deg(rot: np.ndarray) -> tuple[float, float, float]:
    """Convert a 3x3 rotation matrix into (pitch, yaw, roll) in degrees."""
    r = np.asarray(rot, dtype=np.float64)[:3, :3]
    sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(-r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    else:
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = math.atan2(-r[2, 0], sy)
        roll = 0.0
    return (math.degrees(pitch), math.degrees(yaw), math.degrees(roll))


def solve_head_pose_from_landmarks(
    face_2d_full_frame: np.ndarray,
    frame_shape: tuple[int, int],
) -> tuple[float, float, float]:
    """Estimate (pitch, yaw, roll) in degrees using full-frame 2D landmarks & intrinsics."""
    h, w = frame_shape[:2]
    pts = np.asarray(face_2d_full_frame, dtype=np.float64)
    if pts.shape != (6, 2):
        raise ValueError(f"Expected 6 landmark points with shape (6, 2), got {pts.shape}")

    focal_length = float(w)
    cam_matrix = np.array(
        [
            [focal_length, 0.0, w / 2.0],
            [0.0, focal_length, h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    ok, rvec, _tvec = cv2.solvePnP(
        FACE_3D_POINTS,
        pts,
        cam_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise RuntimeError("cv2.solvePnP failed to converge for head pose estimation.")
    rot, _ = cv2.Rodrigues(rvec)
    return rotation_matrix_to_euler_deg(rot)


class HeadPoseEstimator:
    """MediaPipe Tasks FaceLandmarker estimator using facial transformation matrices."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        max_num_faces: int = 10,
        min_detection_confidence: float = 0.3,
    ) -> None:
        self.model_path = Path(model_path) if model_path else (
            get_cache_dir() / "models" / FACE_LANDMARKER_NAME
        )
        if model_path is None:
            download_file_atomic(
                FACE_LANDMARKER_URL,
                self.model_path,
                min_bytes=FACE_LANDMARKER_MIN_BYTES,
            )
        elif not self.model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe face_landmarker.task not found: {self.model_path}"
            )

        self.max_num_faces = max_num_faces
        self.min_detection_confidence = min_detection_confidence
        self._landmarker = self._create_landmarker()

    def _create_landmarker(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        if not hasattr(mp_vision, "FaceLandmarker"):
            raise RuntimeError(
                f"Installed mediapipe ({getattr(mp, '__version__', 'unknown')}) "
                "does not expose mediapipe.tasks.python.vision.FaceLandmarker."
            )

        base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=self.max_num_faces,
            min_face_detection_confidence=self.min_detection_confidence,
            output_facial_transformation_matrixes=True,
            output_face_blendshapes=False,
        )
        return mp_vision.FaceLandmarker.create_from_options(options)

    def estimate_image(self, image_bgr: np.ndarray) -> list[HeadPoseResult]:
        """Detect faces and estimate yaw/pitch/roll (degrees) on a BGR image."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")
        import mediapipe as mp

        h, w = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(image_rgb),
        )
        detection = self._landmarker.detect(mp_image)

        results: list[HeadPoseResult] = []
        landmarks_list = detection.face_landmarks or []
        matrices_list = detection.facial_transformation_matrixes or []

        for idx, lms in enumerate(landmarks_list):
            pts = np.array(
                [(lm.x * w, lm.y * h) for lm in lms], dtype=np.float64
            )
            box = FaceBox(
                x1=int(np.floor(pts[:, 0].min())),
                y1=int(np.floor(pts[:, 1].min())),
                x2=int(np.ceil(pts[:, 0].max())),
                y2=int(np.ceil(pts[:, 1].max())),
                confidence=1.0,
            ).clamp(w, h)

            if idx < len(matrices_list) and matrices_list[idx] is not None:
                mat = np.asarray(matrices_list[idx], dtype=np.float64)
                pitch, yaw, roll = rotation_matrix_to_euler_deg(mat[:3, :3])
            else:
                subset = pts[list(FACE_LM_INDICES)]
                pitch, yaw, roll = solve_head_pose_from_landmarks(subset, (h, w))

            results.append(
                HeadPoseResult(
                    box=box,
                    yaw=yaw,
                    pitch=pitch,
                    roll=roll,
                    landmarks_xy=pts,
                )
            )
        return results

    def estimate_for_boxes(
        self,
        image_bgr: np.ndarray,
        boxes: Sequence[FaceBox],
        *,
        crop_padding: float = 0.35,
    ) -> list[HeadPoseResult]:
        """Estimate head pose on pre-detected face boxes (more reliable for small/group faces).

        Crops each face with padding, runs FaceLandmarker on the crop, and maps
        landmarks cleanly back to full-frame pixel coordinates.
        """
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")
        h, w = image_bgr.shape[:2]
        results: list[HeadPoseResult] = []
        for box in boxes:
            padded = box.pad(crop_padding, w, h)
            crop = image_bgr[padded.y1 : padded.y2, padded.x1 : padded.x2]
            if crop.size == 0:
                continue
            crop_poses = self.estimate_image(crop)
            if not crop_poses:
                continue
            best = crop_poses[0]
            full_lms = (
                crop_landmarks_to_full_frame(best.landmarks_xy, padded)
                if best.landmarks_xy is not None
                else None
            )
            results.append(
                HeadPoseResult(
                    box=box.clamp(w, h),
                    yaw=best.yaw,
                    pitch=best.pitch,
                    roll=best.roll,
                    landmarks_xy=full_lms,
                )
            )
        return results

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> HeadPoseEstimator:
        return self

    def __exit__(self, *args) -> None:
        self.close()


def annotate_pose(
    image_bgr: np.ndarray, poses: Sequence[HeadPoseResult]
) -> np.ndarray:
    """Return a copy of image_bgr annotated with face boxes and yaw/pitch/roll angles."""
    canvas = image_bgr.copy()
    for p in poses:
        cv2.rectangle(canvas, (p.box.x1, p.box.y1), (p.box.x2, p.box.y2), (0, 200, 0), 2)
        text = f"Y:{p.yaw:+.1f} P:{p.pitch:+.1f} R:{p.roll:+.1f}"
        y = max(20, p.box.y1 - 8)
        cv2.putText(
            canvas,
            text,
            (p.box.x1, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 200, 0),
            2,
            cv2.LINE_AA,
        )
    return canvas
