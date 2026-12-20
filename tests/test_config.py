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


def test_seal_detection_rejects_non_ndarray_mask_and_non_unit_confidence() -> None:
    mask = np.ones((4, 4), dtype=np.bool_)

    with pytest.raises(ValueError, match="2D boolean"):
        SealDetection(
            mask=[[True, False], [False, True]],  # type: ignore[arg-type]
            head=None,
            tail=None,
            flippers=(),
            confidence=0.5,
        )

    for bad_confidence in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="confidence"):
            SealDetection(
                mask=mask,
                head=None,
                tail=None,
                flippers=(),
                confidence=bad_confidence,
            )


def test_seal_detection_equality_compares_mask_contents_and_fields() -> None:
    mask_a = np.zeros((8, 8), dtype=np.bool_)
    mask_a[2:5, 2:5] = True
    mask_same = mask_a.copy()
    mask_different = np.zeros((8, 8), dtype=np.bool_)
    mask_other_shape = np.zeros((4, 8), dtype=np.bool_)

    det_a = SealDetection(
        mask=mask_a,
        head=(3, 3),
        tail=(4, 4),
        flippers=((2, 3),),
        confidence=0.9,
    )
    det_same = SealDetection(
        mask=mask_same,
        head=(3, 3),
        tail=(4, 4),
        flippers=((2, 3),),
        confidence=0.9,
    )
    det_diff_mask = SealDetection(
        mask=mask_different,
        head=(3, 3),
        tail=(4, 4),
        flippers=((2, 3),),
        confidence=0.9,
    )
    det_diff_shape = SealDetection(
        mask=mask_other_shape,
        head=(3, 3),
        tail=(4, 4),
        flippers=((2, 3),),
        confidence=0.9,
    )
    det_diff_confidence = SealDetection(
        mask=mask_same,
        head=(3, 3),
        tail=(4, 4),
        flippers=((2, 3),),
        confidence=0.4,
    )
    det_diff_head = SealDetection(
        mask=mask_same,
        head=(1, 1),
        tail=(4, 4),
        flippers=((2, 3),),
        confidence=0.9,
    )
    det_none_head = SealDetection(
        mask=mask_same,
        head=None,
        tail=(4, 4),
        flippers=((2, 3),),
        confidence=0.9,
    )
    det_diff_tail = SealDetection(
        mask=mask_same,
        head=(3, 3),
        tail=None,
        flippers=((2, 3),),
        confidence=0.9,
    )
    det_diff_flippers = SealDetection(
        mask=mask_same,
        head=(3, 3),
        tail=(4, 4),
        flippers=((2, 3), (5, 5)),
        confidence=0.9,
    )

    assert det_a == det_same
    assert det_a != det_diff_mask
    assert det_a != det_diff_shape
    assert det_a != det_diff_confidence
    assert det_a != det_diff_head
    assert det_a != det_none_head
    assert det_a != det_diff_tail
    assert det_a != det_diff_flippers
    assert det_a != "not-a-detection"
    with pytest.raises(TypeError):
        hash(det_a)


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


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"attn_implementation": ""}, "attn_implementation"),
        ({"attn_implementation": "   "}, "attn_implementation"),
        ({"device": ""}, "device"),
        ({"device": "   "}, "device"),
    ],
)
def test_backbone_config_rejects_blank_string_fields(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        BackboneConfig(**kwargs)  # type: ignore[arg-type]


def test_backbone_config_accepts_explicit_device_and_attention_strings() -> None:
    cfg = BackboneConfig(attn_implementation="eager", device="cuda:0")
    assert cfg.attn_implementation == "eager"
    assert cfg.device == "cuda:0"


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


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"proj_dim": 0}, "proj_dim"),
        ({"hidden_dim": -4}, "hidden_dim"),
        ({"dropout": -0.1}, "dropout"),
        ({"dropout": float("nan")}, "dropout"),
        ({"num_keypoint_channels": 0}, "num_keypoint_channels"),
        ({"upsample_factor": 0}, "upsample_factor"),
    ],
)
def test_head_config_rejects_invalid_bounds(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        HeadConfig(**kwargs)  # type: ignore[arg-type]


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


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"batch_size": 0}, "batch_size"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"learning_rate": float("nan")}, "learning_rate"),
        ({"learning_rate": float("inf")}, "learning_rate"),
        ({"weight_decay": -1e-5}, "weight_decay"),
        ({"weight_decay": float("nan")}, "weight_decay"),
        ({"weight_decay": float("inf")}, "weight_decay"),
        ({"val_split": -0.1}, "val_split"),
        ({"val_split": float("nan")}, "val_split"),
        ({"heatmap_sigma": 0.0}, "heatmap_sigma"),
        ({"heatmap_sigma": float("nan")}, "heatmap_sigma"),
        ({"heatmap_sigma": float("inf")}, "heatmap_sigma"),
        ({"mask_loss_weight": -0.5}, "mask_loss_weight"),
        ({"mask_loss_weight": float("nan")}, "mask_loss_weight"),
        ({"mask_loss_weight": float("inf")}, "mask_loss_weight"),
        ({"keypoint_loss_weight": -0.5}, "keypoint_loss_weight"),
        ({"keypoint_loss_weight": float("nan")}, "keypoint_loss_weight"),
        ({"keypoint_loss_weight": float("inf")}, "keypoint_loss_weight"),
        ({"cache_dir": ""}, "cache_dir"),
        ({"cache_dir": "   "}, "cache_dir"),
    ],
)
def test_train_config_rejects_invalid_and_non_finite_values(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        TrainConfig(**kwargs)  # type: ignore[arg-type]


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


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"head_threshold": 1.1}, "head_threshold"),
        ({"tail_threshold": -0.1}, "tail_threshold"),
        ({"flipper_threshold": float("nan")}, "flipper_threshold"),
        ({"min_mask_area": -1}, "min_mask_area"),
        ({"flipper_min_distance": 0}, "flipper_min_distance"),
        ({"max_flippers_per_seal": -1}, "max_flippers_per_seal"),
        ({"batch_size": 0}, "batch_size"),
    ],
)
def test_inference_config_rejects_invalid_thresholds_and_limits(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        InferenceConfig(**kwargs)  # type: ignore[arg-type]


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


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"mask_alpha": float("nan")}, "mask_alpha"),
        ({"contour_thickness": 0}, "contour_thickness"),
        ({"dot_radius": 0}, "dot_radius"),
        ({"dot_outline_thickness": -1}, "dot_outline_thickness"),
    ],
)
def test_render_config_rejects_invalid_geometry(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        RenderConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "bad_color"),
    [
        ("mask_color_bgr", (0, 0)),
        ("mask_color_bgr", (0, 0, 0, 255)),
        ("head_color_bgr", (-1, 0, 255)),
        ("tail_color_bgr", (0, 256, 0)),
        ("flipper_color_bgr", (255, 0, 0.5)),
        ("dot_outline_color_bgr", (True, 255, 255)),
        ("mask_color_bgr", [204, 184, 0]),
    ],
)
def test_render_config_rejects_invalid_bgr_colors(field: str, bad_color: object) -> None:
    with pytest.raises(ValueError, match=field):
        RenderConfig(**{field: bad_color})  # type: ignore[arg-type]


def test_render_config_accepts_bgr_channel_boundaries() -> None:
    cfg = RenderConfig(
        mask_color_bgr=(0, 0, 0),
        head_color_bgr=(255, 255, 255),
        tail_color_bgr=(0, 255, 0),
        flipper_color_bgr=(255, 0, 0),
        dot_outline_color_bgr=(0, 0, 0),
    )
    assert cfg.mask_color_bgr == (0, 0, 0)
    assert cfg.head_color_bgr == (255, 255, 255)


def test_config_and_detection_accept_inclusive_boundary_values() -> None:
    mask = np.zeros((4, 4), dtype=np.bool_)

    det_zero = SealDetection(mask=mask, head=None, tail=None, flippers=(), confidence=0.0)
    det_one = SealDetection(mask=mask, head=None, tail=None, flippers=(), confidence=1.0)
    assert det_zero.confidence == 0.0
    assert det_one.confidence == 1.0

    head_cfg = HeadConfig(dropout=0.0)
    assert head_cfg.dropout == 0.0

    train_cfg = TrainConfig(
        weight_decay=0.0,
        val_split=0.0,
        mask_loss_weight=0.0,
        keypoint_loss_weight=0.0,
    )
    assert train_cfg.weight_decay == 0.0
    assert train_cfg.val_split == 0.0
    assert train_cfg.mask_loss_weight == 0.0
    assert train_cfg.keypoint_loss_weight == 0.0

    inf_cfg = InferenceConfig(
        mask_threshold=0.0,
        head_threshold=1.0,
        tail_threshold=0.0,
        flipper_threshold=1.0,
        min_mask_area=0,
        max_flippers_per_seal=0,
    )
    assert inf_cfg.min_mask_area == 0
    assert inf_cfg.max_flippers_per_seal == 0

    render_transparent = RenderConfig(mask_alpha=0.0, dot_outline_thickness=0)
    render_opaque = RenderConfig(mask_alpha=1.0)
    assert render_transparent.mask_alpha == 0.0
    assert render_transparent.dot_outline_thickness == 0
    assert render_opaque.mask_alpha == 1.0
