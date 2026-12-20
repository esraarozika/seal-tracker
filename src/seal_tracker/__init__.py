"""DINOv3 Seal Identification POC package."""

from seal_tracker.config import (
    COLOR_FLIPPER_BGR,
    COLOR_HEAD_BGR,
    COLOR_MASK_BGR,
    COLOR_TAIL_BGR,
    MASK_ALPHA,
    BackboneConfig,
    HeadConfig,
    InferenceConfig,
    Point,
    RenderConfig,
    SealDetection,
    TrainConfig,
)

__version__ = "0.1.0"

__all__ = [
    "BackboneConfig",
    "COLOR_FLIPPER_BGR",
    "COLOR_HEAD_BGR",
    "COLOR_MASK_BGR",
    "COLOR_TAIL_BGR",
    "HeadConfig",
    "InferenceConfig",
    "MASK_ALPHA",
    "Point",
    "RenderConfig",
    "SealDetection",
    "TrainConfig",
    "__version__",
]
