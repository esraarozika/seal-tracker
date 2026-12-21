"""Frozen-backbone two-head training loop, Gaussian target builder, and `train` CLI handler."""

from __future__ import annotations

import argparse
import copy
import math
import random
import sys
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from seal_tracker.annotate import (
    AnnotationDataset,
    FrameAnnotation,
    SealAnnotation,
    load_annotations,
    rasterize_frame_mask,
    rasterize_polygon_mask,
)
from seal_tracker.backbone import (
    FeatureCache,
    FrozenDinoV3Backbone,
    PatchBackbone,
    assert_backbone_frozen,
)
from seal_tracker.config import BackboneConfig, HeadConfig, Point, TrainConfig
from seal_tracker.heads import SealHeads, save_checkpoint


@dataclass(frozen=True)
class CachedTrainingSample:
    """Pre-extracted frozen patch features paired with rasterized mask & keypoint targets."""

    frame_name: str
    transform_tag: str
    features: Tensor  # (C, H_p, W_p) CPU tensor (fp16/bf16/fp32)
    mask_target: Tensor  # (1, H_out, W_out) float32
    keypoint_target: Tensor  # (3, H_out, W_out) float32
    keypoint_valid: Tensor  # (3, H_out, W_out) float32


@dataclass(frozen=True)
class TrainingResult:
    """Summary returned by `train_heads` after saving the best two-head checkpoint."""

    checkpoint_path: Path
    best_epoch: int
    best_loss: float
    history: list[dict[str, float]]


def _flip_point(point: Point, width: int, height: int, horizontal: bool, vertical: bool) -> Point:
    x, y = point
    if horizontal:
        x = width - 1 - x
    if vertical:
        y = height - 1 - y
    return (x, y)


def flip_frame_annotation(
    frame_ann: FrameAnnotation,
    *,
    horizontal: bool = False,
    vertical: bool = False,
) -> FrameAnnotation:
    """Mirror a `FrameAnnotation` horizontally and/or vertically for geometric augmentation."""
    if not horizontal and not vertical:
        return frame_ann

    w, h = frame_ann.width, frame_ann.height
    flipped_seals: list[SealAnnotation] = []
    for seal in frame_ann.seals:
        poly = tuple(_flip_point(pt, w, h, horizontal, vertical) for pt in seal.polygon)
        head = (
            _flip_point(seal.head, w, h, horizontal, vertical) if seal.head is not None else None
        )
        tail = (
            _flip_point(seal.tail, w, h, horizontal, vertical) if seal.tail is not None else None
        )
        flippers = tuple(_flip_point(pt, w, h, horizontal, vertical) for pt in seal.flippers)
        flipped_seals.append(
            SealAnnotation(polygon=poly, head=head, tail=tail, flippers=flippers)
        )

    return FrameAnnotation(
        frame=frame_ann.frame,
        width=w,
        height=h,
        seals=tuple(flipped_seals),
    )


def _resize_binary_mask(mask_bool: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    out_h, out_w = out_hw
    if mask_bool.shape == (out_h, out_w):
        return mask_bool.astype(np.float32)
    interp = (
        cv2.INTER_AREA
        if (out_h < mask_bool.shape[0] or out_w < mask_bool.shape[1])
        else cv2.INTER_LINEAR
    )
    resized = cv2.resize(mask_bool.astype(np.float32), (out_w, out_h), interpolation=interp)
    return (resized >= 0.5).astype(np.float32)


def _stamp_gaussian(
    heatmap: np.ndarray,
    center_x: float,
    center_y: float,
    sigma: float,
) -> None:
    height, width = heatmap.shape
    radius = max(1, int(round(3.0 * sigma)))
    x0 = max(0, int(np.floor(center_x)) - radius)
    x1 = min(width, int(np.ceil(center_x)) + radius + 1)
    y0 = max(0, int(np.floor(center_y)) - radius)
    y1 = min(height, int(np.ceil(center_y)) + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return

    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    ys = np.arange(y0, y1, dtype=np.float32)[:, None]
    patch = np.exp(-((xs - center_x) ** 2 + (ys - center_y) ** 2) / (2.0 * sigma * sigma))
    np.maximum(heatmap[y0:y1, x0:x1], patch, out=heatmap[y0:y1, x0:x1])


def build_frame_targets(
    frame_ann: FrameAnnotation,
    *,
    out_hw: tuple[int, int],
    heatmap_sigma: float = 2.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build binary seal mask `(1, H, W)`, 3-channel Gaussian heatmaps, and spatial valid mask."""
    out_h, out_w = out_hw
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"out_hw must be positive, got {out_hw}")

    native_mask = rasterize_frame_mask(frame_ann)
    mask_arr = _resize_binary_mask(native_mask, out_hw=out_hw)[None, :, :]

    kp_arr = np.zeros((3, out_h, out_w), dtype=np.float32)
    valid_arr = np.ones((3, out_h, out_w), dtype=np.float32)

    scale_x = out_w / float(frame_ann.width)
    scale_y = out_h / float(frame_ann.height)

    def _proj(pt: Point) -> tuple[float, float]:
        gx = (pt[0] + 0.5) * scale_x - 0.5
        gy = (pt[1] + 0.5) * scale_y - 0.5
        return gx, gy

    for seal in frame_ann.seals:
        seal_mask_out: np.ndarray | None = None
        for channel_idx, keypoint in ((0, seal.head), (1, seal.tail)):
            if keypoint is not None:
                gx, gy = _proj(keypoint)
                _stamp_gaussian(kp_arr[channel_idx], gx, gy, sigma=heatmap_sigma)
            else:
                if seal_mask_out is None:
                    seal_mask_out = _resize_binary_mask(
                        rasterize_polygon_mask(seal.polygon, frame_ann.width, frame_ann.height),
                        out_hw=out_hw,
                    )
                valid_arr[channel_idx, seal_mask_out > 0.5] = 0.0

        for flipper in seal.flippers:
            fx, fy = _proj(flipper)
            _stamp_gaussian(kp_arr[2], fx, fy, sigma=heatmap_sigma)

    # Visible keypoint supervision always takes precedence over an adjacent seal's occlusion mask.
    valid_arr[kp_arr > 0.0] = 1.0

    return (
        torch.from_numpy(mask_arr),
        torch.from_numpy(kp_arr),
        torch.from_numpy(valid_arr),
    )


def compute_joint_loss(
    mask_logits: Tensor,
    keypoint_logits: Tensor,
    mask_target: Tensor,
    keypoint_target: Tensor,
    keypoint_valid: Tensor,
    config: TrainConfig,
    *,
    keypoint_pos_boost: float = 15.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute joint `(total_loss, mask_loss, keypoint_loss)` for connected Mask + Keypoint."""
    bce_mask = F.binary_cross_entropy_with_logits(mask_logits, mask_target)
    mask_probs = torch.sigmoid(mask_logits)
    target_sum = mask_target.sum(dim=(1, 2, 3))
    has_fg = target_sum > 0.0
    if bool(has_fg.any()):
        intersection = (mask_probs * mask_target).sum(dim=(1, 2, 3))
        denom = mask_probs.sum(dim=(1, 2, 3)) + target_sum
        per_sample_dice = 1.0 - (2.0 * intersection + 1.0) / (denom + 1.0)
        dice_loss = per_sample_dice[has_fg].mean()
    else:
        dice_loss = mask_probs.new_tensor(0.0)
    mask_loss = bce_mask + dice_loss

    raw_kp_bce = F.binary_cross_entropy_with_logits(
        keypoint_logits,
        keypoint_target,
        reduction="none",
    )
    kp_weights = (1.0 + keypoint_pos_boost * keypoint_target) * keypoint_valid
    kp_loss = (raw_kp_bce * kp_weights).sum() / kp_weights.sum().clamp_min(1.0)

    total_loss = (
        config.mask_loss_weight * mask_loss + config.keypoint_loss_weight * kp_loss
    )
    return total_loss, mask_loss, kp_loss


def _batch_mask_iou(mask_probs: Tensor, mask_target: Tensor, threshold: float = 0.5) -> float:
    pred = mask_probs >= threshold
    tgt = mask_target >= 0.5
    inter = (pred & tgt).sum().item()
    union = (pred | tgt).sum().item()
    if union == 0:
        return 1.0
    return float(inter / union)


def _iter_shape_grouped_batches(
    samples: Sequence[CachedTrainingSample],
    batch_size: int,
    *,
    rng: random.Random | None = None,
    shuffle: bool = False,
) -> Iterator[list[CachedTrainingSample]]:
    if shuffle and rng is None:
        raise ValueError("rng is required when shuffle=True")
    groups: dict[tuple[int, int], list[CachedTrainingSample]] = defaultdict(list)
    for sample in samples:
        hw = (int(sample.features.shape[1]), int(sample.features.shape[2]))
        groups[hw].append(sample)

    batches: list[list[CachedTrainingSample]] = []
    for group_items in groups.values():
        items = list(group_items)
        if shuffle and rng is not None:
            rng.shuffle(items)
        for start in range(0, len(items), batch_size):
            batches.append(items[start : start + batch_size])

    if shuffle and rng is not None:
        rng.shuffle(batches)
    yield from batches


def _split_frame_annotations(
    frames: Sequence[FrameAnnotation],
    val_split: float,
    seed: int,
) -> tuple[list[FrameAnnotation], list[FrameAnnotation]]:
    items = list(frames)
    if val_split <= 0.0 or len(items) < 2:
        return items, []

    rng = random.Random(seed)
    rng.shuffle(items)
    val_count = max(1, int(round(len(items) * val_split)))
    if val_count >= len(items):
        val_count = len(items) - 1
    return items[val_count:], items[:val_count]


def _extract_cached_samples(
    frame_anns: Sequence[FrameAnnotation],
    *,
    frames_dir: Path,
    backbone: PatchBackbone,
    cache: FeatureCache,
    head_config: HeadConfig,
    train_config: TrainConfig,
    include_augmentations: bool,
) -> list[CachedTrainingSample]:
    samples: list[CachedTrainingSample] = []
    transforms: list[tuple[str, bool, bool]] = [("orig", False, False)]
    if include_augmentations:
        if train_config.enable_hflip:
            transforms.append(("hflip", True, False))
        if train_config.enable_vflip:
            transforms.append(("vflip", False, True))

    for frame_ann in frame_anns:
        frame_path = frames_dir / frame_ann.frame
        if not frame_path.is_file():
            raise FileNotFoundError(f"Annotated frame image not found: {frame_path}")
        raw_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if raw_bgr is None:
            raise RuntimeError(f"Failed to read annotated frame image: {frame_path}")
        if (raw_bgr.shape[1], raw_bgr.shape[0]) != (frame_ann.width, frame_ann.height):
            raise ValueError(
                f"Frame {frame_ann.frame} dimensions {(raw_bgr.shape[1], raw_bgr.shape[0])} "
                f"do not match annotation {(frame_ann.width, frame_ann.height)}"
            )

        for tag, hflip, vflip in transforms:
            if hflip:
                aug_bgr = cv2.flip(raw_bgr, 1)
            elif vflip:
                aug_bgr = cv2.flip(raw_bgr, 0)
            else:
                aug_bgr = raw_bgr

            aug_ann = flip_frame_annotation(frame_ann, horizontal=hflip, vertical=vflip)
            feat = cache.get_or_compute(
                aug_bgr,
                tag,
                lambda img=aug_bgr: backbone.extract_patch_features([img]).squeeze(0),
            )
            if feat.ndim == 4 and feat.shape[0] == 1:
                feat = feat.squeeze(0)

            hp, wp = int(feat.shape[1]), int(feat.shape[2])
            out_hw = (hp * head_config.upsample_factor, wp * head_config.upsample_factor)
            mask_t, kp_t, valid_t = build_frame_targets(
                aug_ann,
                out_hw=out_hw,
                heatmap_sigma=train_config.heatmap_sigma,
            )
            samples.append(
                CachedTrainingSample(
                    frame_name=frame_ann.frame,
                    transform_tag=tag,
                    features=feat,
                    mask_target=mask_t,
                    keypoint_target=kp_t,
                    keypoint_valid=valid_t,
                )
            )
    return samples


def _validate_training_inputs(
    frames_dir: Path | str,
    annotations_path: Path | str,
    out_path: Path | str | None = None,
) -> tuple[Path, AnnotationDataset]:
    if out_path is not None and Path(out_path).is_dir():
        raise ValueError(
            f"Checkpoint output path must be a file path, got directory: {out_path}"
        )
    frames_root = Path(frames_dir)
    if not frames_root.is_dir():
        raise FileNotFoundError(f"Frames directory does not exist: {frames_root}")
    dataset = load_annotations(annotations_path)
    if not dataset.frames:
        raise ValueError(f"Annotation dataset in {annotations_path} contains zero frames")
    for frame_ann in dataset.frames:
        frame_path = frames_root / frame_ann.frame
        if not frame_path.is_file():
            raise FileNotFoundError(f"Annotated frame image not found: {frame_path}")
    return frames_root, dataset


def _collate_batch(
    batch: Sequence[CachedTrainingSample],
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    feats = torch.stack([s.features for s in batch], dim=0).to(device)
    mask_t = torch.stack([s.mask_target for s in batch], dim=0).to(device)
    kp_t = torch.stack([s.keypoint_target for s in batch], dim=0).to(device)
    valid_t = torch.stack([s.keypoint_valid for s in batch], dim=0).to(device)
    return feats, mask_t, kp_t, valid_t


def _run_train_epoch(
    heads: SealHeads,
    samples: Sequence[CachedTrainingSample],
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    *,
    device: torch.device,
    rng: random.Random,
    epoch: int,
) -> dict[str, float]:
    heads.train()
    total_sum = 0.0
    mask_sum = 0.0
    kp_sum = 0.0
    sample_count = 0

    for batch in _iter_shape_grouped_batches(
        samples, config.batch_size, rng=rng, shuffle=True
    ):
        feats, mask_t, kp_t, valid_t = _collate_batch(batch, device)
        outputs = heads(feats)
        loss, mask_loss, kp_loss = compute_joint_loss(
            outputs.mask_logits,
            outputs.keypoint_logits,
            mask_t,
            kp_t,
            valid_t,
            config,
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss encountered at epoch {epoch}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(heads.parameters(), max_norm=5.0)
        optimizer.step()

        bsz = len(batch)
        total_sum += float(loss.item()) * bsz
        mask_sum += float(mask_loss.item()) * bsz
        kp_sum += float(kp_loss.item()) * bsz
        sample_count += bsz

    denom = max(sample_count, 1)
    return {
        "epoch": float(epoch),
        "train_loss": total_sum / denom,
        "train_mask_loss": mask_sum / denom,
        "train_kp_loss": kp_sum / denom,
    }


def _run_val_epoch(
    heads: SealHeads,
    samples: Sequence[CachedTrainingSample],
    config: TrainConfig,
    *,
    device: torch.device,
    epoch: int,
) -> dict[str, float]:
    heads.eval()
    total_sum = 0.0
    mask_sum = 0.0
    kp_sum = 0.0
    iou_sum = 0.0
    sample_count = 0

    with torch.no_grad():
        for batch in _iter_shape_grouped_batches(samples, config.batch_size):
            feats, mask_t, kp_t, valid_t = _collate_batch(batch, device)
            outputs = heads(feats)
            loss, mask_loss, kp_loss = compute_joint_loss(
                outputs.mask_logits,
                outputs.keypoint_logits,
                mask_t,
                kp_t,
                valid_t,
                config,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite validation loss encountered at epoch {epoch}"
                )

            bsz = len(batch)
            total_sum += float(loss.item()) * bsz
            mask_sum += float(mask_loss.item()) * bsz
            kp_sum += float(kp_loss.item()) * bsz
            iou_sum += _batch_mask_iou(outputs.mask_probs, mask_t) * bsz
            sample_count += bsz

    denom = max(sample_count, 1)
    return {
        "val_loss": total_sum / denom,
        "val_mask_loss": mask_sum / denom,
        "val_kp_loss": kp_sum / denom,
        "val_mask_iou": iou_sum / denom,
    }


def train_heads(
    *,
    frames_dir: Path | str,
    annotations_path: Path | str,
    out_path: Path | str,
    backbone: PatchBackbone,
    train_config: TrainConfig | None = None,
    head_config: HeadConfig | None = None,
    verbose: bool = True,
) -> TrainingResult:
    """Train connected `MaskHead` and `KeypointHead` over cached frozen DINOv3 patch features."""
    t_cfg = train_config if train_config is not None else TrainConfig()
    h_cfg = head_config if head_config is not None else HeadConfig()

    if isinstance(backbone, nn.Module):
        assert_backbone_frozen(backbone)

    frames_root, dataset = _validate_training_inputs(frames_dir, annotations_path, out_path)
    train_anns, val_anns = _split_frame_annotations(
        dataset.frames,
        val_split=t_cfg.val_split,
        seed=t_cfg.seed,
    )

    cache_storage_dtype = (
        "float16" if getattr(backbone, "dtype", None) == torch.float16 else "bfloat16"
    )
    cache = FeatureCache(
        cache_dir=t_cfg.cache_dir,
        model_id=backbone.config.model_id,
        max_long_side=backbone.config.max_long_side,
        storage_dtype=cache_storage_dtype,
    )
    train_samples = _extract_cached_samples(
        train_anns,
        frames_dir=frames_root,
        backbone=backbone,
        cache=cache,
        head_config=h_cfg,
        train_config=t_cfg,
        include_augmentations=True,
    )
    val_samples = _extract_cached_samples(
        val_anns,
        frames_dir=frames_root,
        backbone=backbone,
        cache=cache,
        head_config=h_cfg,
        train_config=t_cfg,
        include_augmentations=False,
    )

    torch.manual_seed(t_cfg.seed)
    rng = random.Random(t_cfg.seed)

    device = getattr(backbone, "device", torch.device("cpu"))
    heads = SealHeads(in_channels=backbone.hidden_size, config=h_cfg).to(device)
    optimizer = torch.optim.AdamW(
        heads.parameters(),
        lr=t_cfg.learning_rate,
        weight_decay=t_cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, t_cfg.epochs),
        eta_min=t_cfg.learning_rate * 0.05,
    )

    best_loss = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(heads.state_dict())
    history: list[dict[str, float]] = []

    for epoch in range(1, t_cfg.epochs + 1):
        metrics = _run_train_epoch(
            heads,
            train_samples,
            optimizer,
            t_cfg,
            device=device,
            rng=rng,
            epoch=epoch,
        )
        scheduler.step()

        if val_samples:
            metrics.update(
                _run_val_epoch(
                    heads,
                    val_samples,
                    t_cfg,
                    device=device,
                    epoch=epoch,
                )
            )
            monitor_loss = metrics["val_loss"]
        else:
            monitor_loss = metrics["train_loss"]

        if monitor_loss < best_loss:
            best_loss = monitor_loss
            best_epoch = epoch
            best_state = copy.deepcopy(heads.state_dict())

        history.append(metrics)
        if verbose and (epoch == 1 or epoch == t_cfg.epochs or epoch % 10 == 0):
            val_str = (
                f" | val_loss={metrics['val_loss']:.4f} val_iou={metrics['val_mask_iou']:.3f}"
                if "val_loss" in metrics
                else ""
            )
            print(
                f"Epoch {epoch:03d}/{t_cfg.epochs:03d} | "
                f"train_loss={metrics['train_loss']:.4f} "
                f"(mask={metrics['train_mask_loss']:.4f}, kp={metrics['train_kp_loss']:.4f})"
                f"{val_str}"
            )

    if isinstance(backbone, nn.Module):
        assert_backbone_frozen(backbone)

    if not math.isfinite(best_loss):
        raise RuntimeError("Training completed without a finite monitored loss")

    heads.load_state_dict(best_state)
    ckpt_path = Path(out_path)
    save_checkpoint(
        heads,
        ckpt_path,
        backbone_config=backbone.config,
        extra={
            "best_epoch": best_epoch,
            "best_loss": best_loss,
            "num_train_frames": len(train_anns),
            "num_val_frames": len(val_anns),
            "epochs": t_cfg.epochs,
        },
    )
    return TrainingResult(
        checkpoint_path=ckpt_path,
        best_epoch=best_epoch,
        best_loss=best_loss,
        history=history,
    )


def handle_train(args: argparse.Namespace) -> int:
    """CLI handler for `seal_tracker.cli train`."""
    try:
        backbone_cfg = BackboneConfig(model_id=args.backbone)
        train_cfg = TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            cache_dir=str(args.cache_dir),
        )
        _validate_training_inputs(args.frames_dir, args.annotations, args.out)
        backbone = FrozenDinoV3Backbone.from_pretrained(backbone_cfg)
        result = train_heads(
            frames_dir=args.frames_dir,
            annotations_path=args.annotations,
            out_path=args.out,
            backbone=backbone,
            train_config=train_cfg,
            head_config=HeadConfig(),
        )
    except (FileNotFoundError, ValueError, RuntimeError, AssertionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Saved two-head checkpoint to {result.checkpoint_path} "
        f"(best_epoch={result.best_epoch}, best_loss={result.best_loss:.4f})"
    )
    return 0
