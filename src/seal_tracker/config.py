"""Typed configuration dataclasses, detection model, and visual overlay constants."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Point = tuple[int, int]  # (x, y) pixel coordinates
ColorBGR = tuple[int, int, int]

COLOR_MASK_BGR: ColorBGR = (204, 184, 0)  # Single configurable mask color for all seals
MASK_ALPHA: float = 0.35  # Semi-transparent overlay opacity
COLOR_HEAD_BGR: ColorBGR = (0, 0, 255)  # Red
COLOR_TAIL_BGR: ColorBGR = (0, 255, 0)  # Green
COLOR_FLIPPER_BGR: ColorBGR = (255, 0, 0)  # Blue

VALID_DTYPES: frozenset[str] = frozenset({"bfloat16", "float16", "float32"})


def _validate_unit_interval(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be within [0.0, 1.0], got {value}")


@dataclass(frozen=True)
class SealDetection:
    """Single detected seal at native frame resolution."""

    mask: np.ndarray  # Boolean (H, W) mask at native frame resolution
    head: Point | None
    tail: Point | None
    flippers: tuple[Point, ...]
    confidence: float

    def __post_init__(self) -> None:
        if (
            not isinstance(self.mask, np.ndarray)
            or self.mask.ndim != 2
            or self.mask.dtype != np.bool_
        ):
            raise ValueError(
                "mask must be a 2D boolean numpy.ndarray, "
                f"got type={type(self.mask).__name__}, "
                f"ndim={getattr(self.mask, 'ndim', None)}, "
                f"dtype={getattr(self.mask, 'dtype', None)}"
            )
        _validate_unit_interval("confidence", self.confidence)


@dataclass(frozen=True)
class BackboneConfig:
    """Configuration for the strictly frozen Meta DINOv3 backbone."""

    model_id: str = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    max_long_side: int = 896
    device: str | None = None

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id must be a non-empty Hugging Face model identifier")
        if self.dtype not in VALID_DTYPES:
            raise ValueError(f"dtype must be one of {sorted(VALID_DTYPES)}, got {self.dtype!r}")
        if self.max_long_side <= 0:
            raise ValueError(f"max_long_side must be positive, got {self.max_long_side}")


@dataclass(frozen=True)
class HeadConfig:
    """Architecture settings for connected MaskHead and KeypointHead."""

    proj_dim: int = 128
    hidden_dim: int = 64
    dropout: float = 0.1
    num_keypoint_channels: int = 3  # head, tail, flipper
    upsample_factor: int = 4

    def __post_init__(self) -> None:
        if self.proj_dim <= 0:
            raise ValueError(f"proj_dim must be positive, got {self.proj_dim}")
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {self.hidden_dim}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.num_keypoint_channels <= 0:
            raise ValueError(
                f"num_keypoint_channels must be positive, got {self.num_keypoint_channels}"
            )
        if self.upsample_factor < 1:
            raise ValueError(f"upsample_factor must be >= 1, got {self.upsample_factor}")


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters for the two lightweight heads over frozen features."""

    epochs: int = 80
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    val_split: float = 0.15
    seed: int = 42
    mask_loss_weight: float = 1.0
    keypoint_loss_weight: float = 2.0
    heatmap_sigma: float = 2.0
    enable_hflip: bool = True
    enable_vflip: bool = True
    cache_dir: str = "artifacts/feature_cache"

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError(f"epochs must be positive, got {self.epochs}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be non-negative, got {self.weight_decay}")
        if not 0.0 <= self.val_split < 1.0:
            raise ValueError(f"val_split must be in [0.0, 1.0), got {self.val_split}")
        if self.heatmap_sigma <= 0:
            raise ValueError(f"heatmap_sigma must be positive, got {self.heatmap_sigma}")


@dataclass(frozen=True)
class InferenceConfig:
    """Thresholds and post-processing parameters for seal mask & keypoint extraction."""

    mask_threshold: float = 0.5
    min_mask_area: int = 100
    head_threshold: float = 0.3
    tail_threshold: float = 0.3
    flipper_threshold: float = 0.3
    flipper_min_distance: int = 12
    max_flippers_per_seal: int = 4
    batch_size: int = 4

    def __post_init__(self) -> None:
        _validate_unit_interval("mask_threshold", self.mask_threshold)
        _validate_unit_interval("head_threshold", self.head_threshold)
        _validate_unit_interval("tail_threshold", self.tail_threshold)
        _validate_unit_interval("flipper_threshold", self.flipper_threshold)
        if self.min_mask_area < 0:
            raise ValueError(f"min_mask_area must be non-negative, got {self.min_mask_area}")
        if self.flipper_min_distance < 1:
            raise ValueError(
                f"flipper_min_distance must be >= 1, got {self.flipper_min_distance}"
            )
        if self.max_flippers_per_seal < 0:
            raise ValueError(
                f"max_flippers_per_seal must be non-negative, got {self.max_flippers_per_seal}"
            )
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")


@dataclass(frozen=True)
class RenderConfig:
    """Visual styling for the semi-transparent mask, contour, dots, and legend overlay."""

    mask_color_bgr: ColorBGR = COLOR_MASK_BGR
    mask_alpha: float = MASK_ALPHA
    contour_thickness: int = 2
    head_color_bgr: ColorBGR = COLOR_HEAD_BGR
    tail_color_bgr: ColorBGR = COLOR_TAIL_BGR
    flipper_color_bgr: ColorBGR = COLOR_FLIPPER_BGR
    dot_radius: int = 5
    dot_outline_color_bgr: ColorBGR = (255, 255, 255)
    dot_outline_thickness: int = 1
    show_legend: bool = True

    def __post_init__(self) -> None:
        _validate_unit_interval("mask_alpha", self.mask_alpha)
        if self.contour_thickness < 1:
            raise ValueError(f"contour_thickness must be >= 1, got {self.contour_thickness}")
        if self.dot_radius < 1:
            raise ValueError(f"dot_radius must be >= 1, got {self.dot_radius}")
        if self.dot_outline_thickness < 0:
            raise ValueError(
                f"dot_outline_thickness must be non-negative, got {self.dot_outline_thickness}"
            )
