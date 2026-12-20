"""Typed configuration dataclasses, detection model, and visual overlay constants."""

from __future__ import annotations

import math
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


def _validate_positive(name: str, value: float) -> None:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be finite and positive, got {value}")


def _validate_non_negative(name: str, value: float) -> None:
    if not (math.isfinite(value) and value >= 0):
        raise ValueError(f"{name} must be finite and non-negative, got {value}")


def _validate_non_empty_str(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")


def _validate_bgr_color(name: str, value: ColorBGR) -> None:
    if (
        not isinstance(value, tuple)
        or len(value) != 3
        or not all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255 for c in value)
    ):
        raise ValueError(f"{name} must be a 3-tuple of ints in [0, 255], got {value!r}")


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

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SealDetection):
            return NotImplemented
        return (
            self.head == other.head
            and self.tail == other.tail
            and self.flippers == other.flippers
            and self.confidence == other.confidence
            and np.array_equal(self.mask, other.mask)
        )


@dataclass(frozen=True)
class BackboneConfig:
    """Configuration for the strictly frozen Meta DINOv3 backbone."""

    model_id: str = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    max_long_side: int = 896
    device: str | None = None

    def __post_init__(self) -> None:
        _validate_non_empty_str("model_id", self.model_id)
        if self.dtype not in VALID_DTYPES:
            raise ValueError(f"dtype must be one of {sorted(VALID_DTYPES)}, got {self.dtype!r}")
        _validate_non_empty_str("attn_implementation", self.attn_implementation)
        _validate_positive("max_long_side", self.max_long_side)
        if self.device is not None:
            _validate_non_empty_str("device", self.device)


@dataclass(frozen=True)
class HeadConfig:
    """Architecture settings for connected MaskHead and KeypointHead."""

    proj_dim: int = 128
    hidden_dim: int = 64
    dropout: float = 0.1
    num_keypoint_channels: int = 3  # head, tail, flipper
    upsample_factor: int = 4

    def __post_init__(self) -> None:
        _validate_positive("proj_dim", self.proj_dim)
        _validate_positive("hidden_dim", self.hidden_dim)
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        _validate_positive("num_keypoint_channels", self.num_keypoint_channels)
        _validate_positive("upsample_factor", self.upsample_factor)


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
        _validate_positive("epochs", self.epochs)
        _validate_positive("batch_size", self.batch_size)
        _validate_positive("learning_rate", self.learning_rate)
        _validate_non_negative("weight_decay", self.weight_decay)
        if not 0.0 <= self.val_split < 1.0:
            raise ValueError(f"val_split must be in [0.0, 1.0), got {self.val_split}")
        _validate_non_negative("mask_loss_weight", self.mask_loss_weight)
        _validate_non_negative("keypoint_loss_weight", self.keypoint_loss_weight)
        _validate_positive("heatmap_sigma", self.heatmap_sigma)
        _validate_non_empty_str("cache_dir", self.cache_dir)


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
        _validate_non_negative("min_mask_area", self.min_mask_area)
        _validate_positive("flipper_min_distance", self.flipper_min_distance)
        _validate_non_negative("max_flippers_per_seal", self.max_flippers_per_seal)
        _validate_positive("batch_size", self.batch_size)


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
        _validate_bgr_color("mask_color_bgr", self.mask_color_bgr)
        _validate_unit_interval("mask_alpha", self.mask_alpha)
        _validate_positive("contour_thickness", self.contour_thickness)
        _validate_bgr_color("head_color_bgr", self.head_color_bgr)
        _validate_bgr_color("tail_color_bgr", self.tail_color_bgr)
        _validate_bgr_color("flipper_color_bgr", self.flipper_color_bgr)
        _validate_positive("dot_radius", self.dot_radius)
        _validate_bgr_color("dot_outline_color_bgr", self.dot_outline_color_bgr)
        _validate_non_negative("dot_outline_thickness", self.dot_outline_thickness)
