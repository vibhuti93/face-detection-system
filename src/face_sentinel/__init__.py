"""Face Sentinel — modular face detection, recognition, and head-pose pipeline."""

from face_sentinel.config import (
    DEFAULT_CACHE_DIR,
    DetectorConfig,
    FaceBox,
    PipelineConfig,
    QualityConfig,
    RecognizerConfig,
    detect_device,
    get_cache_dir,
)

__all__ = [
    "DEFAULT_CACHE_DIR",
    "DetectorConfig",
    "FaceBox",
    "PipelineConfig",
    "QualityConfig",
    "RecognizerConfig",
    "detect_device",
    "get_cache_dir",
]
__version__ = "0.1.0"
