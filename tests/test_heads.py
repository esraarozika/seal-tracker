"""Unit tests for connected MaskHead -> KeypointHead architecture and checkpoint I/O."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from seal_tracker.config import BackboneConfig, HeadConfig
from seal_tracker.heads import (
    KeypointHead,
    MaskHead,
    SealHeads,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
)


@pytest.mark.parametrize(
    ("in_channels", "hp", "wp", "upsample"),
    [
        (1280, 18, 32, 4),  # 16:9 drone on ViT-H+
        (1280, 32, 18, 4),  # 9:16 portrait on ViT-H+
        (4096, 12, 16, 2),  # ViT-7B width
        (384, 14, 14, 1),  # square grid with upsample_factor=1
    ],
)
def test_seal_heads_output_shapes_and_half_precision_input_casting(
    in_channels: int,
    hp: int,
    wp: int,
    upsample: int,
) -> None:
    cfg = HeadConfig(proj_dim=64, hidden_dim=32, upsample_factor=upsample)
    heads = SealHeads(in_channels=in_channels, config=cfg)

    features_bf16 = torch.randn(2, in_channels, hp, wp, dtype=torch.bfloat16)
    with torch.no_grad():
        outputs = heads(features_bf16)

    expected_h = hp * upsample
    expected_w = wp * upsample
    assert outputs.mask_logits.shape == (2, 1, expected_h, expected_w)
    assert outputs.mask_probs.shape == (2, 1, expected_h, expected_w)
    assert outputs.keypoint_logits.shape == (2, 3, expected_h, expected_w)
    assert outputs.mask_logits.dtype == torch.float32
    assert outputs.keypoint_logits.dtype == torch.float32
    assert float(outputs.mask_probs.min()) >= 0.0
    assert float(outputs.mask_probs.max()) <= 1.0


def test_keypoint_head_depends_on_both_patch_features_and_mask_map() -> None:
    torch.manual_seed(0)
    cfg = HeadConfig(proj_dim=32, hidden_dim=16, dropout=0.0, upsample_factor=4)
    kp_head = KeypointHead(in_channels=64, config=cfg)
    kp_head.eval()

    features = torch.randn(1, 64, 8, 12)
    mask_zeros = torch.zeros(1, 1, 32, 48)
    mask_ones = torch.ones(1, 1, 32, 48)

    with torch.no_grad():
        out_zero_mask = kp_head(features, mask_zeros)
        out_one_mask = kp_head(features, mask_ones)
        out_diff_feat = kp_head(features + 2.0, mask_zeros)

    assert out_zero_mask.shape == (1, 3, 32, 48)
    assert not torch.allclose(out_zero_mask, out_one_mask), (
        "KeypointHead output must respond to MaskHead's predicted seal mask map"
    )
    assert not torch.allclose(out_zero_mask, out_diff_feat), (
        "KeypointHead output must respond to frozen DINOv3 patch features"
    )


def test_checkpoint_roundtrip_preserves_weights_and_excludes_backbone(tmp_path: Path) -> None:
    torch.manual_seed(7)
    head_cfg = HeadConfig(proj_dim=64, hidden_dim=32, dropout=0.15, upsample_factor=4)
    backbone_cfg = BackboneConfig(model_id="facebook/dinov3-vith16plus-pretrain-lvd1689m")
    heads = SealHeads(in_channels=1280, config=head_cfg)

    ckpt_path = tmp_path / "artifacts" / "heads.pt"
    save_checkpoint(
        heads,
        ckpt_path,
        backbone_config=backbone_cfg,
        extra={"epoch": 12, "val_loss": 0.25},
    )
    assert ckpt_path.is_file()

    reloaded, meta = load_checkpoint(ckpt_path, map_location="cpu")
    assert reloaded.in_channels == 1280
    assert reloaded.config == head_cfg
    assert meta["backbone_model_id"] == backbone_cfg.model_id
    assert meta["extra"] == {"epoch": 12, "val_loss": 0.25}

    # Exact tensor equality and strictly head-only keys (no backbone tensors)
    orig_state = heads.state_dict()
    reloaded_state = reloaded.state_dict()
    assert set(orig_state.keys()) == set(reloaded_state.keys())
    for key in orig_state:
        assert key.startswith(("mask_head.", "keypoint_head."))
        assert torch.equal(orig_state[key], reloaded_state[key])


def test_training_step_updates_heads_while_dummy_frozen_backbone_never_drifts() -> None:
    torch.manual_seed(42)

    class DummyFrozenBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 64, kernel_size=4, stride=4)
            for param in self.parameters():
                param.requires_grad = False
            self.eval()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return self.conv(x)

    backbone = DummyFrozenBackbone()
    initial_backbone_weights = {
        name: param.detach().clone() for name, param in backbone.named_parameters()
    }

    heads = SealHeads(in_channels=64, config=HeadConfig(proj_dim=32, hidden_dim=16))
    initial_head_weights = {
        name: param.detach().clone() for name, param in heads.named_parameters()
    }

    optimizer = torch.optim.AdamW(heads.parameters(), lr=1e-2)
    images = torch.randn(2, 3, 32, 48)
    features = backbone(images)
    outputs = heads(features)

    mask_target = torch.zeros_like(outputs.mask_logits)
    mask_target[:, :, 4:12, 8:20] = 1.0
    kp_target = torch.zeros_like(outputs.keypoint_logits)
    kp_target[:, 0, 6, 10] = 1.0

    loss = (
        nn.functional.binary_cross_entropy_with_logits(outputs.mask_logits, mask_target)
        + nn.functional.binary_cross_entropy_with_logits(outputs.keypoint_logits, kp_target)
    )
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Backbone remained strictly frozen with zero parameter drift
    for name, param in backbone.named_parameters():
        assert param.requires_grad is False
        assert param.grad is None
        assert torch.equal(param, initial_backbone_weights[name])

    # Both MaskHead and KeypointHead received gradients and updated
    mask_changed = any(
        not torch.equal(param, initial_head_weights[name])
        for name, param in heads.named_parameters()
        if name.startswith("mask_head.")
    )
    kp_changed = any(
        not torch.equal(param, initial_head_weights[name])
        for name, param in heads.named_parameters()
        if name.startswith("keypoint_head.")
    )
    assert mask_changed
    assert kp_changed


def test_heads_remain_lightweight_for_vith_backbone() -> None:
    mask_head = MaskHead(in_channels=1280, config=HeadConfig())
    kp_head = KeypointHead(in_channels=1280, config=HeadConfig())
    total_params = count_parameters(mask_head) + count_parameters(kp_head)
    # Compact bottleneck keeps total trainable head size well under 1M params
    assert 10_000 < total_params < 1_000_000


def test_load_checkpoint_raises_value_error_on_malformed_dict(tmp_path: Path) -> None:
    bad_ckpt = tmp_path / "malformed.pt"
    torch.save({"checkpoint_version": 1, "in_channels": 32}, bad_ckpt)

    with pytest.raises(ValueError, match="missing required key|Invalid checkpoint"):
        load_checkpoint(bad_ckpt, map_location="cpu")

    bad_cfg_ckpt = tmp_path / "bad_cfg.pt"
    torch.save(
        {
            "checkpoint_version": 1,
            "in_channels": 32,
            "head_config": {"unknown_field": 123},
            "state_dict": {},
        },
        bad_cfg_ckpt,
    )
    with pytest.raises(ValueError, match="head_config"):
        load_checkpoint(bad_cfg_ckpt, map_location="cpu")


def test_keypoint_head_preserves_small_mask_activation_when_downsampling() -> None:
    torch.manual_seed(1)
    cfg = HeadConfig(proj_dim=16, hidden_dim=16, dropout=0.0, upsample_factor=4)
    kp_head = KeypointHead(in_channels=32, config=cfg)
    kp_head.eval()

    features = torch.zeros(1, 32, 4, 4)
    mask_empty = torch.zeros(1, 1, 16, 16)
    # Single pixel in corner (0, 0) of a 4x4 cell — bilinear downsampling skips it, area keeps it.
    mask_corner = torch.zeros(1, 1, 16, 16)
    mask_corner[0, 0, 0, 0] = 1.0

    with torch.no_grad():
        out_empty = kp_head(features, mask_empty)
        out_corner = kp_head(features, mask_corner)

    assert not torch.allclose(out_empty, out_corner)

