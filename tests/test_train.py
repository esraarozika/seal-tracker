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
    min_val_loss = min(entry["val_loss"] for entry in result.history)
    assert result.best_loss == pytest.approx(min_val_loss)
    assert result.history[result.best_epoch - 1]["val_loss"] == pytest.approx(result.best_loss)
    assert result.best_loss < result.history[0]["val_loss"]

    # Backbone stayed strictly frozen with exact zero parameter drift
    for name, param in backbone.named_parameters():
        assert param.requires_grad is False
        assert torch.equal(param, initial_backbone_weights[name])

    # Checkpoint reloads cleanly with expected metadata and trained weights
    reloaded, meta = load_checkpoint(ckpt_path, map_location="cpu")
    assert reloaded.in_channels == 32
    assert reloaded.config == head_cfg
    assert meta["backbone_model_id"] == "dummy/dinov3-tiny"
    assert meta["extra"]["best_epoch"] == result.best_epoch
    assert meta["extra"]["best_loss"] == pytest.approx(result.best_loss)

    # Confirm the saved checkpoint actually contains the trained best weights (not epoch-0 init)
    sample_img = cv2.imread(str(frames_dir / "0000_clip.png"), cv2.IMREAD_COLOR)
    assert sample_img is not None
    reloaded.eval()
    with torch.no_grad():
        feats = backbone.extract_patch_features([sample_img])
        preds = reloaded(feats)
        hp, wp = int(feats.shape[2]), int(feats.shape[3])
        from seal_tracker.annotate import load_annotations

        first_ann = load_annotations(ann_path).frames[0]
        m_t, k_t, v_t = build_frame_targets(
            first_ann,
            out_hw=(hp * head_cfg.upsample_factor, wp * head_cfg.upsample_factor),
            heatmap_sigma=train_cfg.heatmap_sigma,
        )
        reloaded_loss, _, _ = compute_joint_loss(
            preds.mask_logits,
            preds.keypoint_logits,
            m_t.unsqueeze(0),
            k_t.unsqueeze(0),
            v_t.unsqueeze(0),
            train_cfg,
        )
    assert float(reloaded_loss) < result.history[0]["train_loss"]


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


def test_compute_joint_loss_ignores_masked_occluded_keypoint_regions() -> None:
    mask_logits = torch.zeros(1, 1, 16, 16)
    mask_target = torch.zeros(1, 1, 16, 16)
    kp_target = torch.zeros(1, 3, 16, 16)
    kp_target[0, 0, 4, 4] = 1.0

    # Region [10:14, 10:14] on head channel is occluded (valid == 0)
    valid_mask = torch.ones(1, 3, 16, 16)
    valid_mask[0, 0, 10:14, 10:14] = 0.0

    kp_logits_a = torch.zeros(1, 3, 16, 16, requires_grad=True)
    kp_logits_b = torch.zeros(1, 3, 16, 16)
    kp_logits_b[0, 0, 10:14, 10:14] = 50.0  # Extreme activation inside occluded region
    kp_logits_b.requires_grad_(True)

    cfg = TrainConfig()
    _, _, kp_loss_a = compute_joint_loss(
        mask_logits, kp_logits_a, mask_target, kp_target, valid_mask, cfg
    )
    kp_loss_a.backward()
    _, _, kp_loss_b = compute_joint_loss(
        mask_logits, kp_logits_b, mask_target, kp_target, valid_mask, cfg
    )
    kp_loss_b.backward()

    assert float(kp_loss_a.detach()) == pytest.approx(float(kp_loss_b.detach()))
    assert kp_logits_b.grad is not None
    assert float(kp_logits_b.grad[0, 0, 10:14, 10:14].abs().max()) == 0.0


def test_train_heads_caches_bfloat16_without_fp16_overflow_and_handles_mixed_resolutions(
    tmp_path: Path,
) -> None:
    frames_dir = tmp_path / "mixed_frames"
    frames_dir.mkdir(parents=True)
    frame_anns: list[FrameAnnotation] = []
    specs = [
        ("0000_land.png", 160, 96),
        ("0001_port.png", 96, 160),
        ("0002_land.png", 160, 96),
        ("0003_port.png", 96, 160),
    ]
    for name, width, height in specs:
        img = np.full((height, width, 3), 90, dtype=np.uint8)
        assert cv2.imwrite(str(frames_dir / name), img)
        frame_anns.append(
            FrameAnnotation(
                frame=name,
                width=width,
                height=height,
                seals=(
                    SealAnnotation(
                        polygon=((16, 16), (64, 16), (64, 64), (16, 64)),
                        head=(24, 32),
                        tail=(56, 48),
                        flippers=(),
                    ),
                ),
            )
        )

    ann_path = tmp_path / "mixed_annotations.json"
    save_annotations(AnnotationDataset(frames=tuple(frame_anns)), ann_path)

    class _HighMagnitudeBackbone(nn.Module):
        """Emits finite bfloat16-range activations (>65504) that overflow float16 to inf."""

        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                hidden_size=16,
                patch_size=16,
                num_register_tokens=0,
            )
            self.dummy_param = nn.Parameter(torch.zeros(1))

        def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
            bsz, _, h, w = pixel_values.shape
            num_patches = (h // 16) * (w // 16)
            tokens = torch.full(
                (bsz, 1 + num_patches, 16),
                70_000.0,
                device=pixel_values.device,
                dtype=pixel_values.dtype,
            )
            return SimpleNamespace(last_hidden_state=tokens)

    backbone = FrozenDinoV3Backbone.from_model(
        _HighMagnitudeBackbone(),
        config=BackboneConfig(
            model_id="dummy/high-mag",
            max_long_side=160,
            device="cpu",
            dtype="bfloat16",
        ),
    )
    cache_dir = tmp_path / "bf16_cache"
    result = train_heads(
        frames_dir=frames_dir,
        annotations_path=ann_path,
        out_path=tmp_path / "mixed_heads.pt",
        backbone=backbone,
        train_config=TrainConfig(
            epochs=3,
            batch_size=2,
            val_split=0.25,
            enable_hflip=False,
            enable_vflip=False,
            cache_dir=str(cache_dir),
        ),
        head_config=HeadConfig(proj_dim=16, hidden_dim=16, dropout=0.0, upsample_factor=2),
        verbose=False,
    )

    assert np.isfinite(result.best_loss)
    assert all(np.isfinite(entry["train_loss"]) for entry in result.history)
    cached_files = list(cache_dir.glob("*.pt"))
    assert cached_files
    sample_cached = torch.load(cached_files[0], map_location="cpu", weights_only=True)
    assert sample_cached.dtype == torch.bfloat16
    assert torch.isfinite(sample_cached).all()


def test_build_frame_targets_masks_occluded_tail_region() -> None:
    frame_ann = FrameAnnotation(
        frame="occluded_tail.png",
        width=160,
        height=96,
        seals=(
            SealAnnotation(
                polygon=((20, 20), (80, 20), (80, 76), (20, 76)),
                head=(30, 48),
                tail=None,
                flippers=(),
            ),
        ),
    )
    _mask, kp, valid = build_frame_targets(frame_ann, out_hw=(24, 40), heatmap_sigma=1.5)

    assert float(kp[0].max()) > 0.85
    assert float(kp[1].max()) == 0.0
    # Center of seal polygon (x=50/160*40=12.5 -> 12, y=48/96*24=12) is masked on tail channel
    assert float(valid[1, 12, 12]) == 0.0
    assert float(valid[0, 12, 12]) == 1.0
    # Background outside seal stays valid on tail channel
    assert float(valid[1, 0, 0]) == 1.0


def test_build_frame_targets_preserves_visible_keypoint_overlapping_occluded_seal() -> None:
    # Seal 1 has a visible tail at (78, 48); Seal 2 overlaps that region with an occluded tail.
    frame_ann = FrameAnnotation(
        frame="adjacent_seals.png",
        width=160,
        height=96,
        seals=(
            SealAnnotation(
                polygon=((20, 20), (84, 20), (84, 76), (20, 76)),
                head=(30, 48),
                tail=(78, 48),
                flippers=(),
            ),
            SealAnnotation(
                polygon=((72, 20), (140, 20), (140, 76), (72, 76)),
                head=(130, 48),
                tail=None,
                flippers=(),
            ),
        ),
    )
    _mask, kp, valid = build_frame_targets(frame_ann, out_hw=(24, 40), heatmap_sigma=1.5)

    # Every pixel carrying Seal 1's visible tail Gaussian must remain valid for supervision
    visible_tail_pixels = kp[1] > 0.0
    assert bool(visible_tail_pixels.any())
    assert float(valid[1][visible_tail_pixels].min()) == 1.0

    # Non-overlapping interior of Seal 2 (far right, e.g. x=128 -> col 32, y=48 -> row 12) stays 0
    assert float(kp[1, 12, 32]) == 0.0
    assert float(valid[1, 12, 32]) == 0.0


def test_train_heads_keeps_validation_frames_unaugmented(tmp_path: Path) -> None:
    frames_dir = tmp_path / "asym_frames"
    frames_dir.mkdir(parents=True)
    frame_anns: list[FrameAnnotation] = []
    for idx in range(4):
        name = f"{idx:04d}_asym.png"
        # Asymmetric visual marker per frame so orig, hflip, and vflip all hash distinctly
        img = np.full((96, 160, 3), 60 + idx * 10, dtype=np.uint8)
        img[8:28, 10 + idx * 4 : 34 + idx * 4] = (200, 50, 30)
        assert cv2.imwrite(str(frames_dir / name), img)
        frame_anns.append(
            FrameAnnotation(
                frame=name,
                width=160,
                height=96,
                seals=(
                    SealAnnotation(
                        polygon=((16, 16), (64, 16), (64, 64), (16, 64)),
                        head=(24, 32),
                        tail=(56, 48),
                        flippers=(),
                    ),
                ),
            )
        )
    ann_path = tmp_path / "asym_annotations.json"
    save_annotations(AnnotationDataset(frames=tuple(frame_anns)), ann_path)

    backbone = FrozenDinoV3Backbone.from_model(
        _DummyTinyViT(hidden_size=24, patch_size=16),
        config=BackboneConfig(
            model_id="dummy/val-no-aug",
            max_long_side=160,
            device="cpu",
            dtype="float32",
        ),
    )
    cache_dir = tmp_path / "val_no_aug_cache"
    train_heads(
        frames_dir=frames_dir,
        annotations_path=ann_path,
        out_path=tmp_path / "heads.pt",
        backbone=backbone,
        train_config=TrainConfig(
            epochs=2,
            batch_size=4,
            val_split=0.25,
            enable_hflip=True,
            enable_vflip=True,
            cache_dir=str(cache_dir),
        ),
        head_config=HeadConfig(proj_dim=16, hidden_dim=16, dropout=0.0, upsample_factor=2),
        verbose=False,
    )

    # 3 train frames * 3 views (orig/hflip/vflip) + 1 val frame * 1 view (orig only) = 10
    assert len(list(cache_dir.glob("*.pt"))) == 10


def test_train_heads_fails_fast_on_non_finite_loss_without_writing_checkpoint(
    tmp_path: Path,
) -> None:
    frames_dir, ann_path = _make_synthetic_dataset(tmp_path)
    ckpt_path = tmp_path / "artifacts" / "diverged.pt"

    class _NaNBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                hidden_size=16,
                patch_size=16,
                num_register_tokens=0,
            )
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
            bsz, _, h, w = pixel_values.shape
            num_patches = (h // 16) * (w // 16)
            tokens = torch.full(
                (bsz, 1 + num_patches, 16),
                float("nan"),
                device=pixel_values.device,
                dtype=pixel_values.dtype,
            )
            return SimpleNamespace(last_hidden_state=tokens)

    backbone = FrozenDinoV3Backbone.from_model(
        _NaNBackbone(),
        config=BackboneConfig(
            model_id="dummy/nan-backbone",
            max_long_side=160,
            device="cpu",
            dtype="float32",
        ),
    )

    with pytest.raises(RuntimeError, match="[Nn]on-finite"):
        train_heads(
            frames_dir=frames_dir,
            annotations_path=ann_path,
            out_path=ckpt_path,
            backbone=backbone,
            train_config=TrainConfig(
                epochs=3,
                batch_size=2,
                val_split=0.2,
                enable_hflip=False,
                enable_vflip=False,
                cache_dir=str(tmp_path / "nan_cache"),
            ),
            head_config=HeadConfig(proj_dim=16, hidden_dim=16, dropout=0.0, upsample_factor=2),
            verbose=False,
        )

    assert not ckpt_path.exists()


def test_compute_joint_loss_does_not_inflate_mask_loss_on_zero_seal_hard_negatives() -> None:
    # Realistic 128x224 head output grid for a 0-seal hard-negative frame
    empty_target = torch.zeros(2, 1, 128, 224)
    kp_target = torch.zeros(2, 3, 128, 224)
    valid_mask = torch.ones(2, 3, 128, 224)

    confident_bg_logits = torch.full_like(empty_target, -5.0)
    false_pos_logits = torch.full_like(empty_target, 4.0)
    kp_logits = torch.full_like(kp_target, -5.0)

    cfg = TrainConfig()
    _, bg_mask_loss, _ = compute_joint_loss(
        confident_bg_logits, kp_logits, empty_target, kp_target, valid_mask, cfg
    )
    _, fp_mask_loss, _ = compute_joint_loss(
        false_pos_logits, kp_logits, empty_target, kp_target, valid_mask, cfg
    )

    assert float(bg_mask_loss) < 0.05
    assert float(fp_mask_loss) > 3.0

    # Mixed batch (1 positive seal frame + 1 empty background frame) also stays low for good preds
    mixed_target = torch.zeros(2, 1, 128, 224)
    mixed_target[0, 0, 40:80, 80:140] = 1.0
    mixed_good_logits = torch.where(mixed_target > 0.5, 5.0, -5.0)
    _, mixed_mask_loss, _ = compute_joint_loss(
        mixed_good_logits, kp_logits, mixed_target, kp_target, valid_mask, cfg
    )
    assert float(mixed_mask_loss) < 0.05


def test_train_heads_restores_best_epoch_weights_when_later_epochs_worsen(
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    frames_dir = tmp_path / "overfit_frames"
    frames_dir.mkdir(parents=True)

    # Identical visual input across 2 frames with opposite targets (full-frame seal vs empty)
    # so whichever lands in train vs val, overfitting train degrades val loss after epoch 1.
    img = np.full((96, 160, 3), 100, dtype=np.uint8)
    assert cv2.imwrite(str(frames_dir / "0000_full.png"), img)
    assert cv2.imwrite(str(frames_dir / "0001_empty.png"), img)
    frame_anns = [
        FrameAnnotation(
            frame="0000_full.png",
            width=160,
            height=96,
            seals=(
                SealAnnotation(
                    polygon=((0, 0), (159, 0), (159, 95), (0, 95)),
                    head=(30, 48),
                    tail=(130, 48),
                    flippers=(),
                ),
            ),
        ),
        FrameAnnotation(frame="0001_empty.png", width=160, height=96, seals=()),
    ]

    ann_path = tmp_path / "overfit_annotations.json"
    save_annotations(AnnotationDataset(frames=tuple(frame_anns)), ann_path)

    backbone = FrozenDinoV3Backbone.from_model(
        _DummyTinyViT(hidden_size=24, patch_size=16),
        config=BackboneConfig(
            model_id="dummy/overfit",
            max_long_side=160,
            device="cpu",
            dtype="float32",
        ),
    )
    train_cfg = TrainConfig(
        epochs=8,
        batch_size=2,
        learning_rate=5e-2,
        val_split=0.5,
        seed=0,
        enable_hflip=False,
        enable_vflip=False,
        cache_dir=str(tmp_path / "overfit_cache"),
    )
    head_cfg = HeadConfig(proj_dim=16, hidden_dim=16, dropout=0.0, upsample_factor=2)
    ckpt_path = tmp_path / "best_heads.pt"

    result = train_heads(
        frames_dir=frames_dir,
        annotations_path=ann_path,
        out_path=ckpt_path,
        backbone=backbone,
        train_config=train_cfg,
        head_config=head_cfg,
        verbose=False,
    )

    final_val_loss = result.history[-1]["val_loss"]
    assert result.best_epoch < train_cfg.epochs
    assert final_val_loss > result.best_loss + 0.05

    # Re-evaluate reloaded checkpoint on the held-out validation frame to verify exact rollback
    from seal_tracker.train import _split_frame_annotations

    _, val_anns = _split_frame_annotations(
        frame_anns, val_split=train_cfg.val_split, seed=train_cfg.seed
    )
    assert len(val_anns) == 1
    reloaded, _ = load_checkpoint(ckpt_path, map_location="cpu")
    reloaded.eval()
    with torch.no_grad():
        feats = backbone.extract_patch_features([img])
        preds = reloaded(feats)
        hp, wp = int(feats.shape[2]), int(feats.shape[3])
        m_t, k_t, v_t = build_frame_targets(
            val_anns[0],
            out_hw=(hp * head_cfg.upsample_factor, wp * head_cfg.upsample_factor),
            heatmap_sigma=train_cfg.heatmap_sigma,
        )
        reloaded_val_loss, _, _ = compute_joint_loss(
            preds.mask_logits,
            preds.keypoint_logits,
            m_t.unsqueeze(0),
            k_t.unsqueeze(0),
            v_t.unsqueeze(0),
            train_cfg,
        )

    assert float(reloaded_val_loss) == pytest.approx(result.best_loss, rel=1e-2)
    assert float(reloaded_val_loss) < final_val_loss


def test_cli_train_validates_inputs_before_loading_backbone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from seal_tracker.cli import main

    def _forbid_backbone_load(_cfg: BackboneConfig) -> FrozenDinoV3Backbone:
        raise AssertionError("Backbone must not be downloaded before validating training inputs")

    monkeypatch.setattr(
        FrozenDinoV3Backbone,
        "from_pretrained",
        staticmethod(_forbid_backbone_load),
    )

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    # 1. Missing --annotations fails fast without loading backbone
    code_missing_ann = main(
        [
            "train",
            "--frames-dir",
            str(frames_dir),
            "--annotations",
            str(tmp_path / "missing.json"),
            "--out",
            str(tmp_path / "heads.pt"),
        ]
    )
    assert code_missing_ann == 1
    assert "not found" in capsys.readouterr().err

    # 2. Missing --frames-dir fails fast without loading backbone
    empty_ann = tmp_path / "empty.json"
    save_annotations(AnnotationDataset(frames=()), empty_ann)
    code_missing_dir = main(
        [
            "train",
            "--frames-dir",
            str(tmp_path / "no-such-frames-dir"),
            "--annotations",
            str(empty_ann),
            "--out",
            str(tmp_path / "heads.pt"),
        ]
    )
    assert code_missing_dir == 1
    assert "does not exist" in capsys.readouterr().err

    # 3. Empty annotations dataset fails fast without loading backbone
    code_empty_ds = main(
        [
            "train",
            "--frames-dir",
            str(frames_dir),
            "--annotations",
            str(empty_ann),
            "--out",
            str(tmp_path / "heads.pt"),
        ]
    )
    assert code_empty_ds == 1
    assert "zero frames" in capsys.readouterr().err

    # 4. Existing directory passed as --out fails fast without loading backbone
    valid_frames_dir, valid_ann = _make_synthetic_dataset(tmp_path / "valid_ds")
    existing_out_dir = tmp_path / "out_is_dir"
    existing_out_dir.mkdir()
    code_out_dir = main(
        [
            "train",
            "--frames-dir",
            str(valid_frames_dir),
            "--annotations",
            str(valid_ann),
            "--out",
            str(existing_out_dir),
        ]
    )
    assert code_out_dir == 1
    assert "directory" in capsys.readouterr().err


def test_extract_cached_samples_aligns_flipped_image_features_with_flipped_targets(
    tmp_path: Path,
) -> None:
    from seal_tracker.backbone import FeatureCache
    from seal_tracker.train import _extract_cached_samples

    class _SpatialPoolBackbone(nn.Module):
        """Preserves spatial intensity per patch so feature location mirrors image location."""

        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                hidden_size=8,
                patch_size=16,
                num_register_tokens=0,
            )
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
            pooled = nn.functional.avg_pool2d(pixel_values[:, :1], kernel_size=16, stride=16)
            grid = pooled.expand(-1, 8, -1, -1)
            bsz, ch, _hp, _wp = grid.shape
            patches = grid.flatten(2).transpose(1, 2)
            cls = torch.zeros(bsz, 1, ch, device=pixel_values.device, dtype=pixel_values.dtype)
            return SimpleNamespace(last_hidden_state=torch.cat([cls, patches], dim=1))

    frames_dir = tmp_path / "spatial_frames"
    frames_dir.mkdir()
    # Dark image with a single bright rectangle strictly in the top-left quadrant
    img = np.zeros((96, 160, 3), dtype=np.uint8)
    img[0:32, 0:48] = 255
    assert cv2.imwrite(str(frames_dir / "quad.png"), img)

    frame_ann = FrameAnnotation(
        frame="quad.png",
        width=160,
        height=96,
        seals=(
            SealAnnotation(
                polygon=((0, 0), (47, 0), (47, 31), (0, 31)),
                head=(12, 12),
                tail=(36, 20),
                flippers=(),
            ),
        ),
    )
    backbone = FrozenDinoV3Backbone.from_model(
        _SpatialPoolBackbone(),
        config=BackboneConfig(
            model_id="dummy/spatial",
            max_long_side=160,
            device="cpu",
            dtype="float32",
        ),
    )
    cache = FeatureCache(
        cache_dir=tmp_path / "spatial_cache",
        model_id="dummy/spatial",
        max_long_side=160,
        storage_dtype="bfloat16",
    )
    samples = _extract_cached_samples(
        [frame_ann],
        frames_dir=frames_dir,
        backbone=backbone,
        cache=cache,
        head_config=HeadConfig(upsample_factor=2),
        train_config=TrainConfig(enable_hflip=True, enable_vflip=True),
        include_augmentations=True,
    )
    by_tag = {s.transform_tag: s for s in samples}
    assert set(by_tag.keys()) == {"orig", "hflip", "vflip"}

    def _peak_quadrant(grid_2d: torch.Tensor) -> tuple[str, str]:
        h, w = grid_2d.shape
        flat_idx = int(torch.argmax(grid_2d).item())
        y, x = divmod(flat_idx, w)
        return ("top" if y < h // 2 else "bottom"), ("left" if x < w // 2 else "right")

    expected = {
        "orig": ("top", "left"),
        "hflip": ("top", "right"),
        "vflip": ("bottom", "left"),
    }
    for tag, quad in expected.items():
        sample = by_tag[tag]
        assert _peak_quadrant(sample.features[0].float()) == quad
        assert _peak_quadrant(sample.mask_target[0]) == quad
        assert _peak_quadrant(sample.keypoint_target[0]) == quad


def test_train_heads_evaluates_validation_in_eval_mode_with_dropout(tmp_path: Path) -> None:
    torch.manual_seed(0)
    frames_dir, ann_path = _make_synthetic_dataset(tmp_path)
    ckpt_path = tmp_path / "dropout_heads.pt"

    backbone = FrozenDinoV3Backbone.from_model(
        _DummyTinyViT(hidden_size=24, patch_size=16),
        config=BackboneConfig(
            model_id="dummy/dropout-eval",
            max_long_side=160,
            device="cpu",
            dtype="float32",
        ),
    )
    train_cfg = TrainConfig(
        epochs=4,
        batch_size=4,
        learning_rate=1e-2,
        val_split=0.2,
        seed=42,
        enable_hflip=False,
        enable_vflip=False,
        cache_dir=str(tmp_path / "dropout_cache"),
    )
    head_cfg = HeadConfig(proj_dim=16, hidden_dim=16, dropout=0.8, upsample_factor=2)

    result = train_heads(
        frames_dir=frames_dir,
        annotations_path=ann_path,
        out_path=ckpt_path,
        backbone=backbone,
        train_config=train_cfg,
        head_config=head_cfg,
        verbose=False,
    )

    # Re-evaluate the saved best checkpoint in eval() mode on the exact held-out val frame
    # using bfloat16-cached features; if validation had left Dropout2d(0.8) active, val_loss
    # would diverge sharply from deterministic eval() loss.
    from seal_tracker.annotate import load_annotations
    from seal_tracker.train import _split_frame_annotations

    _, val_anns = _split_frame_annotations(
        load_annotations(ann_path).frames,
        val_split=train_cfg.val_split,
        seed=train_cfg.seed,
    )
    assert len(val_anns) == 1
    val_ann = val_anns[0]
    val_img = cv2.imread(str(frames_dir / val_ann.frame), cv2.IMREAD_COLOR)
    assert val_img is not None

    reloaded, _ = load_checkpoint(ckpt_path, map_location="cpu")
    reloaded.eval()
    with torch.no_grad():
        feats = backbone.extract_patch_features([val_img]).to(dtype=torch.bfloat16)
        preds = reloaded(feats)
        hp, wp = int(feats.shape[2]), int(feats.shape[3])
        m_t, k_t, v_t = build_frame_targets(
            val_ann,
            out_hw=(hp * head_cfg.upsample_factor, wp * head_cfg.upsample_factor),
            heatmap_sigma=train_cfg.heatmap_sigma,
        )
        eval_val_loss, _, _ = compute_joint_loss(
            preds.mask_logits,
            preds.keypoint_logits,
            m_t.unsqueeze(0),
            k_t.unsqueeze(0),
            v_t.unsqueeze(0),
            train_cfg,
        )

    assert float(eval_val_loss) == pytest.approx(result.best_loss, abs=1e-4)


