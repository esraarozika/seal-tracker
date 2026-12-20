"""Unit tests for seal_tracker.config dataclasses, constants, and validation."""

from dataclasses import FrozenInstanceError, asdict

import numpy as np
import pytest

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


def test_visual_overlay_constants_match_spec() -> None:
    assert COLOR_MASK_BGR == (204, 184, 0)
    assert MASK_ALPHA == pytest.approx(0.35)
    assert COLOR_HEAD_BGR == (0, 0, 255)
    assert COLOR_TAIL_BGR == (0, 255, 0)
    assert COLOR_FLIPPER_BGR == (255, 0, 0)


def test_seal_detection_stores_native_mask_and_optional_keypoints() -> None:
    mask = np.zeros((48, 64), dtype=np.bool_)
    mask[10:20, 15:35] = True
    head: Point = (18, 14)
    flippers: tuple[Point, ...] = ((24, 19), (28, 12))

    detection = SealDetection(
        mask=mask,
        head=head,
        tail=None,
        flippers=flippers,
        confidence=0.92,
    )

    assert detection.mask.shape == (48, 64)
    assert detection.mask.dtype == np.bool_
    assert detection.head == (18, 14)
    assert detection.tail is None
    assert detection.flippers == ((24, 19), (28, 12))
    assert detection.confidence == pytest.approx(0.92)


def test_seal_detection_is_frozen_and_validates_mask_and_confidence() -> None:
    mask = np.ones((8, 8), dtype=np.bool_)
    detection = SealDetection(mask=mask, head=None, tail=None, flippers=(), confidence=0.5)

    with pytest.raises(FrozenInstanceError):
        detection.confidence = 0.8  # type: ignore[misc]

    with pytest.raises(ValueError, match="2D boolean"):
        SealDetection(
            mask=np.zeros((8, 8, 1), dtype=np.bool_),
            head=None,
            tail=None,
            flippers=(),
            confidence=0.5,
        )

    with pytest.raises(ValueError, match="2D boolean"):
        SealDetection(
            mask=np.zeros((8, 8), dtype=np.uint8),
            head=None,
            tail=None,
            flippers=(),
            confidence=0.5,
        )

    with pytest.raises(ValueError, match="confidence"):
        SealDetection(mask=mask, head=None, tail=None, flippers=(), confidence=1.5)


def test_backbone_config_defaults_and_validation() -> None:
    cfg = BackboneConfig()

    assert cfg.model_id == "facebook/dinov3-vith16plus-pretrain-lvd1689m"
    assert cfg.dtype == "bfloat16"
    assert cfg.attn_implementation == "sdpa"
    assert cfg.max_long_side > 0
    assert cfg.device is None

    with pytest.raises(ValueError, match="dtype"):
        BackboneConfig(dtype="int8")

    with pytest.raises(ValueError, match="model_id"):
        BackboneConfig(model_id="   ")

    with pytest.raises(ValueError, match="max_long_side"):
        BackboneConfig(max_long_side=0)


def test_head_config_defaults_and_roundtrip_dict() -> None:
    cfg = HeadConfig()

    assert cfg.proj_dim > 0
    assert cfg.hidden_dim > 0
    assert cfg.num_keypoint_channels == 3
    assert 0.0 <= cfg.dropout < 1.0
    assert cfg.upsample_factor >= 1
    assert HeadConfig(**asdict(cfg)) == cfg

    with pytest.raises(ValueError, match="dropout"):
        HeadConfig(dropout=1.0)


def test_train_config_defaults_and_validation() -> None:
    cfg = TrainConfig()

    assert cfg.epochs > 0
    assert cfg.batch_size > 0
    assert cfg.learning_rate > 0
    assert 0.0 <= cfg.val_split < 1.0
    assert cfg.heatmap_sigma > 0

    with pytest.raises(ValueError, match="val_split"):
        TrainConfig(val_split=1.0)

    with pytest.raises(ValueError, match="epochs"):
        TrainConfig(epochs=0)


def test_inference_config_defaults_and_validation() -> None:
    cfg = InferenceConfig()

    assert 0.0 <= cfg.mask_threshold <= 1.0
    assert cfg.min_mask_area >= 0
    assert 0.0 <= cfg.head_threshold <= 1.0
    assert 0.0 <= cfg.tail_threshold <= 1.0
    assert 0.0 <= cfg.flipper_threshold <= 1.0
    assert cfg.flipper_min_distance >= 1
    assert cfg.max_flippers_per_seal >= 0
    assert cfg.batch_size > 0

    with pytest.raises(ValueError, match="mask_threshold"):
        InferenceConfig(mask_threshold=-0.1)


def test_render_config_defaults_and_validation() -> None:
    cfg = RenderConfig()

    assert cfg.mask_color_bgr == COLOR_MASK_BGR
    assert cfg.mask_alpha == pytest.approx(MASK_ALPHA)
    assert cfg.head_color_bgr == COLOR_HEAD_BGR
    assert cfg.tail_color_bgr == COLOR_TAIL_BGR
    assert cfg.flipper_color_bgr == COLOR_FLIPPER_BGR
    assert cfg.show_legend is True

    with pytest.raises(ValueError, match="mask_alpha"):
        RenderConfig(mask_alpha=1.2)
