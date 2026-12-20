"""Unit tests for frozen-backbone two-head training loop, target builder, and CLI."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from seal_tracker.annotate import (
    AnnotationDataset,
    FrameAnnotation,
    SealAnnotation,
    save_annotations,
)
from seal_tracker.backbone import FrozenDinoV3Backbone
from seal_tracker.config import BackboneConfig, HeadConfig, TrainConfig
from seal_tracker.heads import load_checkpoint
from seal_tracker.train import (
    build_frame_targets,
    compute_joint_loss,
    flip_frame_annotation,
    train_heads,
)


class _DummyTinyViT(nn.Module):
    """Fast CPU-only fake DINOv3 backbone with CLS + 2 register tokens."""

    def __init__(self, hidden_size: int = 32, patch_size: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            patch_size=patch_size,
            num_register_tokens=2,
        )
        self.proj = nn.Conv2d(3, hidden_size, kernel_size=patch_size, stride=patch_size)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        grid = self.proj(pixel_values)
        bsz, ch, hp, wp = grid.shape
        patches = grid.flatten(2).transpose(1, 2)
        prefix = torch.zeros(bsz, 3, ch, device=pixel_values.device, dtype=pixel_values.dtype)
        return SimpleNamespace(last_hidden_state=torch.cat([prefix, patches], dim=1))


def test_build_frame_targets_handles_multi_seal_occluded_and_zero_seal_frames() -> None:
    # 0-seal background frame -> all-zero mask & heatmaps, valid everywhere
    empty_ann = FrameAnnotation(frame="bg.png", width=160, height=96, seals=())
    mask_empty, kp_empty, valid_empty = build_frame_targets(
        empty_ann, out_hw=(24, 40), heatmap_sigma=1.5
    )
    assert mask_empty.shape == (1, 24, 40)
    assert kp_empty.shape == (3, 24, 40)
    assert valid_empty.shape == (3, 24, 40)
    assert float(mask_empty.sum()) == 0.0
    assert float(kp_empty.sum()) == 0.0
    assert float(valid_empty.min()) == 1.0

    # Frame with 2 seals: seal 1 has head+tail+2 flippers, seal 2 has occluded head
    frame_ann = FrameAnnotation(
        frame="seals.png",
        width=160,
        height=96,
        seals=(
            SealAnnotation(
                polygon=((16, 16), (64, 16), (64, 64), (16, 64)),
                head=(24, 32),
                tail=(60, 48),
                flippers=((40, 20), (44, 60)),
            ),
            SealAnnotation(
                polygon=((100, 20), (148, 20), (148, 76), (100, 76)),
                head=None,
                tail=(140, 50),
                flippers=(),
            ),
        ),
    )
    mask, kp, valid = build_frame_targets(frame_ann, out_hw=(24, 40), heatmap_sigma=1.5)

    assert float(mask.max()) == 1.0
    assert float(mask.min()) == 0.0
    # Peak values close to 1.0 in head, tail, and flipper channels
    assert float(kp[0].max()) > 0.85
    assert float(kp[1].max()) > 0.85
    assert float(kp[2].max()) > 0.85
    # Occluded head inside seal 2 (x~124/160*40=31, y~48/96*24=12) is masked out on head channel
    assert float(valid[0, 12, 31]) == 0.0
    # Tail channel remains valid inside seal 2 since tail is annotated
    assert float(valid[1, 12, 31]) == 1.0


def test_flip_frame_annotation_mirrors_polygons_and_keypoints_accurately() -> None:
    ann = FrameAnnotation(
        frame="f.png",
        width=100,
        height=80,
        seals=(
            SealAnnotation(
                polygon=((10, 20), (30, 20), (30, 40)),
                head=(12, 25),
                tail=None,
                flippers=((20, 35),),
            ),
        ),
    )
    hflipped = flip_frame_annotation(ann, horizontal=True, vertical=False)
    assert hflipped.seals[0].polygon == ((89, 20), (69, 20), (69, 40))
    assert hflipped.seals[0].head == (87, 25)
    assert hflipped.seals[0].tail is None
    assert hflipped.seals[0].flippers == ((79, 35),)

    vflipped = flip_frame_annotation(ann, horizontal=False, vertical=True)
    assert vflipped.seals[0].polygon == ((10, 59), (30, 59), (30, 39))
    assert vflipped.seals[0].head == (12, 54)


def test_compute_joint_loss_is_finite_and_lower_for_accurate_predictions() -> None:
    mask_target = torch.zeros(2, 1, 16, 16)
    mask_target[0, 0, 4:10, 4:10] = 1.0
    kp_target = torch.zeros(2, 3, 16, 16)
    kp_target[0, 0, 6, 6] = 1.0
    valid_mask = torch.ones(2, 3, 16, 16)

    good_mask_logits = torch.where(mask_target > 0.5, 4.0, -4.0)
    bad_mask_logits = -good_mask_logits
    good_kp_logits = torch.where(kp_target > 0.5, 4.0, -4.0)
    bad_kp_logits = -good_kp_logits

    cfg = TrainConfig()
    good_total, good_m, good_k = compute_joint_loss(
        good_mask_logits, good_kp_logits, mask_target, kp_target, valid_mask, cfg
    )
    bad_total, bad_m, bad_k = compute_joint_loss(
        bad_mask_logits, bad_kp_logits, mask_target, kp_target, valid_mask, cfg
    )

    assert torch.isfinite(good_total)
    assert float(good_m) < float(bad_m)
    assert float(good_k) < float(bad_k)
    assert float(good_total) < float(bad_total)


def _make_synthetic_dataset(tmp_path: Path) -> tuple[Path, Path]:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_anns: list[FrameAnnotation] = []

    for idx in range(6):
        name = f"{idx:04d}_clip.png"
        # Draw a clear high-contrast oval "seal" on frames 0..4 and empty water on frame 5
        img = np.full((96, 160, 3), (120, 100, 40), dtype=np.uint8)
        if idx < 5:
            cx = 55 + (idx % 3) * 20
            cy = 48
            cv2.rectangle(img, (cx - 24, cy - 14), (cx + 24, cy + 14), (40, 45, 50), -1)
            cv2.circle(img, (cx - 18, cy), 4, (20, 20, 20), -1)
            poly = (
                (cx - 24, cy - 14),
                (cx + 24, cy - 14),
                (cx + 24, cy + 14),
                (cx - 24, cy + 14),
            )
            seals = (
                SealAnnotation(
                    polygon=poly,
                    head=(cx - 18, cy),
                    tail=(cx + 20, cy),
                    flippers=((cx, cy + 12),),
                ),
            )
        else:
            seals = ()

        assert cv2.imwrite(str(frames_dir / name), img)
        frame_anns.append(FrameAnnotation(frame=name, width=160, height=96, seals=seals))

    ann_path = tmp_path / "train_annotations.json"
    save_annotations(AnnotationDataset(frames=tuple(frame_anns)), ann_path)
    return frames_dir, ann_path


def test_train_heads_decreases_loss_keeps_backbone_frozen_and_saves_checkpoint(
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    frames_dir, ann_path = _make_synthetic_dataset(tmp_path)
    ckpt_path = tmp_path / "artifacts" / "heads.pt"

    backbone_cfg = BackboneConfig(
        model_id="dummy/dinov3-tiny",
        max_long_side=160,
        device="cpu",
        dtype="float32",
    )
    backbone = FrozenDinoV3Backbone.from_model(
        _DummyTinyViT(hidden_size=32, patch_size=16),
        config=backbone_cfg,
    )
    initial_backbone_weights = {
        name: param.detach().clone() for name, param in backbone.named_parameters()
    }

    train_cfg = TrainConfig(
        epochs=12,
        batch_size=4,
        learning_rate=1e-2,
        val_split=0.2,
        seed=42,
        enable_hflip=True,
        enable_vflip=False,
        cache_dir=str(tmp_path / "feature_cache"),
    )
    head_cfg = HeadConfig(proj_dim=16, hidden_dim=16, dropout=0.0, upsample_factor=2)

    result = train_heads(
        frames_dir=frames_dir,
        annotations_path=ann_path,
        out_path=ckpt_path,
        backbone=backbone,
        train_config=train_cfg,
        head_config=head_cfg,
    )

    assert ckpt_path.is_file()
    assert len(result.history) == 12
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]
    assert "val_loss" in result.history[0]

    # Backbone stayed strictly frozen with exact zero parameter drift
    for name, param in backbone.named_parameters():
        assert param.requires_grad is False
        assert torch.equal(param, initial_backbone_weights[name])

    # Checkpoint reloads cleanly with expected metadata
    reloaded, meta = load_checkpoint(ckpt_path, map_location="cpu")
    assert reloaded.in_channels == 32
    assert reloaded.config == head_cfg
    assert meta["backbone_model_id"] == "dummy/dinov3-tiny"


def test_cli_train_wires_arguments_and_invokes_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from seal_tracker import train as train_mod
    from seal_tracker.cli import main

    frames_dir, ann_path = _make_synthetic_dataset(tmp_path)
    ckpt_path = tmp_path / "heads.pt"

    def _fake_from_pretrained(cfg: BackboneConfig) -> FrozenDinoV3Backbone:
        return FrozenDinoV3Backbone.from_model(
            _DummyTinyViT(hidden_size=24, patch_size=16),
            config=BackboneConfig(
                model_id=cfg.model_id,
                max_long_side=160,
                device="cpu",
                dtype="float32",
            ),
        )

    monkeypatch.setattr(
        FrozenDinoV3Backbone,
        "from_pretrained",
        staticmethod(_fake_from_pretrained),
    )
    # Also ensure CLI uses clean custom cache_dir & small epochs
    orig_train_heads = train_mod.train_heads
    captured: dict[str, object] = {}

    def _spy_train_heads(**kwargs: object) -> object:
        captured.update(kwargs)
        return orig_train_heads(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(train_mod, "train_heads", _spy_train_heads)

    code = main(
        [
            "train",
            "--frames-dir",
            str(frames_dir),
            "--annotations",
            str(ann_path),
            "--out",
            str(ckpt_path),
            "--epochs",
            "3",
            "--batch-size",
            "2",
            "--lr",
            "0.005",
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )

    assert code == 0
    assert ckpt_path.is_file()
    assert captured["out_path"] == ckpt_path
