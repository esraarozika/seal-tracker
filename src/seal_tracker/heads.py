"""Connected lightweight MaskHead and KeypointHead modules and checkpoint I/O."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from seal_tracker._io import atomic_write_path
from seal_tracker.config import BackboneConfig, HeadConfig

CHECKPOINT_VERSION: int = 1


def _choose_num_groups(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _conv_norm_act(in_ch: int, out_ch: int, kernel_size: int = 3) -> nn.Sequential:
    padding = kernel_size // 2
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
        nn.GroupNorm(_choose_num_groups(out_ch), out_ch),
        nn.GELU(),
    )


class _SpatialDecoder(nn.Module):
    """Lightweight progressive bilinear upsampling decoder with zero checkerboard artifacts."""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        out_channels: int,
        upsample_factor: int,
    ) -> None:
        super().__init__()
        self.upsample_factor = upsample_factor

        num_halvings = 0
        scale = 1
        while scale * 2 <= upsample_factor:
            scale *= 2
            num_halvings += 1

        self.num_doublings = num_halvings
        self.refine_blocks = nn.ModuleList()

        cur_ch = in_channels
        if num_halvings == 0:
            self.refine_blocks.append(_conv_norm_act(cur_ch, hidden_dim, kernel_size=3))
            cur_ch = hidden_dim
        else:
            for _ in range(num_halvings):
                self.refine_blocks.append(_conv_norm_act(cur_ch, hidden_dim, kernel_size=3))
                cur_ch = hidden_dim

        self.needs_final_resize = scale != upsample_factor
        self.final_refine = (
            _conv_norm_act(cur_ch, hidden_dim, kernel_size=3)
            if self.needs_final_resize
            else nn.Identity()
        )
        self.out_conv = nn.Conv2d(hidden_dim, out_channels, kernel_size=1)

    def forward(self, x: Tensor, target_hw: tuple[int, int]) -> Tensor:
        out = x
        if self.num_doublings == 0:
            out = self.refine_blocks[0](out)
        else:
            for block in self.refine_blocks:
                out = F.interpolate(out, scale_factor=2.0, mode="bilinear", align_corners=False)
                out = block(out)

        if out.shape[-2:] != target_hw:
            out = F.interpolate(out, size=target_hw, mode="bilinear", align_corners=False)
            out = self.final_refine(out)

        return self.out_conv(out)


class MaskHead(nn.Module):
    """Lightweight Head 1: maps frozen DINOv3 patch features to seal mask logits."""

    def __init__(self, in_channels: int, config: HeadConfig | None = None) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        self.in_channels = in_channels
        self.config = config if config is not None else HeadConfig()

        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, self.config.proj_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_choose_num_groups(self.config.proj_dim), self.config.proj_dim),
            nn.GELU(),
            nn.Dropout2d(p=self.config.dropout) if self.config.dropout > 0.0 else nn.Identity(),
        )
        self.decoder = _SpatialDecoder(
            in_channels=self.config.proj_dim,
            hidden_dim=self.config.hidden_dim,
            out_channels=1,
            upsample_factor=self.config.upsample_factor,
        )

    def forward(self, patch_features: Tensor) -> Tensor:
        if patch_features.ndim != 4:
            raise ValueError(
                "Expected 4D patch_features (B, C, H_p, W_p), "
                f"got shape {tuple(patch_features.shape)}"
            )
        if patch_features.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} channels, got {patch_features.shape[1]}"
            )
        x = patch_features.to(dtype=torch.float32)
        _, _, hp, wp = x.shape
        target_hw = (hp * self.config.upsample_factor, wp * self.config.upsample_factor)
        return self.decoder(self.proj(x), target_hw=target_hw)


class KeypointHead(nn.Module):
    """Lightweight Head 2: consumes frozen DINOv3 features + MaskHead's predicted seal mask."""

    def __init__(self, in_channels: int, config: HeadConfig | None = None) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        self.in_channels = in_channels
        self.config = config if config is not None else HeadConfig()

        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, self.config.proj_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_choose_num_groups(self.config.proj_dim), self.config.proj_dim),
            nn.GELU(),
            nn.Dropout2d(p=self.config.dropout) if self.config.dropout > 0.0 else nn.Identity(),
        )
        self.decoder = _SpatialDecoder(
            in_channels=self.config.proj_dim + 1,
            hidden_dim=self.config.hidden_dim,
            out_channels=self.config.num_keypoint_channels,
            upsample_factor=self.config.upsample_factor,
        )

    def forward(self, patch_features: Tensor, mask_probs: Tensor) -> Tensor:
        if patch_features.ndim != 4:
            raise ValueError(
                "Expected 4D patch_features (B, C, H_p, W_p), "
                f"got shape {tuple(patch_features.shape)}"
            )
        if mask_probs.ndim != 4 or mask_probs.shape[1] != 1:
            raise ValueError(
                f"Expected 4D mask_probs (B, 1, H_m, W_m), got shape {tuple(mask_probs.shape)}"
            )
        if patch_features.shape[0] != mask_probs.shape[0]:
            raise ValueError(
                f"Batch size mismatch: features={patch_features.shape[0]}, "
                f"mask_probs={mask_probs.shape[0]}"
            )
        if patch_features.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} channels, got {patch_features.shape[1]}"
            )

        x = patch_features.to(dtype=torch.float32)
        mask = mask_probs.to(dtype=torch.float32)
        _, _, hp, wp = x.shape

        projected = self.proj(x)
        if mask.shape[-2:] != (hp, wp):
            if mask.shape[-2] >= hp and mask.shape[-1] >= wp:
                aligned_mask = F.interpolate(mask, size=(hp, wp), mode="area")
            else:
                aligned_mask = F.interpolate(
                    mask, size=(hp, wp), mode="bilinear", align_corners=False
                )
        else:
            aligned_mask = mask

        fused = torch.cat([projected, aligned_mask], dim=1)
        target_hw = (hp * self.config.upsample_factor, wp * self.config.upsample_factor)
        return self.decoder(fused, target_hw=target_hw)


class HeadOutputs(NamedTuple):
    """Outputs of the connected `MaskHead -> KeypointHead` forward pass."""

    mask_logits: Tensor
    mask_probs: Tensor
    keypoint_logits: Tensor


class SealHeads(nn.Module):
    """Combined connected two-head decoder over frozen DINOv3 spatial patch features."""

    def __init__(self, in_channels: int, config: HeadConfig | None = None) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.config = config if config is not None else HeadConfig()
        self.mask_head = MaskHead(in_channels=in_channels, config=self.config)
        self.keypoint_head = KeypointHead(in_channels=in_channels, config=self.config)

    def forward(
        self,
        patch_features: Tensor,
        *,
        detach_mask_for_keypoints: bool = False,
    ) -> HeadOutputs:
        mask_logits = self.mask_head(patch_features)
        mask_probs = torch.sigmoid(mask_logits)
        mask_for_kp = mask_probs.detach() if detach_mask_for_keypoints else mask_probs
        keypoint_logits = self.keypoint_head(patch_features, mask_for_kp)
        return HeadOutputs(
            mask_logits=mask_logits,
            mask_probs=mask_probs,
            keypoint_logits=keypoint_logits,
        )


def count_parameters(module: nn.Module, *, trainable_only: bool = True) -> int:
    """Count parameters in a PyTorch module."""
    return sum(p.numel() for p in module.parameters() if (not trainable_only or p.requires_grad))


def save_checkpoint(
    heads: SealHeads,
    path: Path | str,
    *,
    backbone_config: BackboneConfig | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Atomically save only the lightweight head weights and metadata (never DINOv3 weights)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    backbone_cfg = backbone_config if backbone_config is not None else BackboneConfig()
    cpu_state = {k: v.detach().cpu() for k, v in heads.state_dict().items()}
    payload: dict[str, Any] = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "in_channels": int(heads.in_channels),
        "head_config": asdict(heads.config),
        "backbone_model_id": backbone_cfg.model_id,
        "backbone_max_long_side": int(backbone_cfg.max_long_side),
        "extra": dict(extra) if extra is not None else {},
        "state_dict": cpu_state,
    }

    atomic_write_path(target, lambda tmp_path: torch.save(payload, tmp_path))


def load_checkpoint(
    path: Path | str,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[SealHeads, dict[str, Any]]:
    """Load `SealHeads` and metadata from a lightweight head checkpoint."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {source}")

    payload = torch.load(source, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid checkpoint format in {source}")
    if payload.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint_version {payload.get('checkpoint_version')!r}; "
            f"expected {CHECKPOINT_VERSION}"
        )

    required_keys = ("in_channels", "head_config", "state_dict")
    missing = [key for key in required_keys if key not in payload]
    if missing:
        raise ValueError(f"Invalid checkpoint in {source}: missing required key(s) {missing}")

    raw_head_config = payload["head_config"]
    if not isinstance(raw_head_config, dict):
        raise ValueError(f"Invalid checkpoint head_config in {source}: expected dict")

    try:
        in_channels = int(payload["in_channels"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid checkpoint in_channels in {source}") from exc

    try:
        head_cfg = HeadConfig(**raw_head_config)
    except TypeError as exc:
        raise ValueError(f"Invalid checkpoint head_config in {source}: {exc}") from exc

    heads = SealHeads(in_channels=in_channels, config=head_cfg)
    try:
        heads.load_state_dict(payload["state_dict"], strict=True)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"Invalid checkpoint state_dict in {source}: {exc}") from exc
    heads.to(device=map_location)

    metadata: dict[str, Any] = {
        "checkpoint_version": payload["checkpoint_version"],
        "in_channels": in_channels,
        "backbone_model_id": payload.get("backbone_model_id", BackboneConfig().model_id),
        "backbone_max_long_side": payload.get(
            "backbone_max_long_side", BackboneConfig().max_long_side
        ),
        "extra": payload.get("extra", {}),
    }
    return heads, metadata
