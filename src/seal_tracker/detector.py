"""Pure-CPU mask/keypoint post-processing and end-to-end seal video inference."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn

from seal_tracker._io import atomic_write_path
from seal_tracker.backbone import (
    FrozenDinoV3Backbone,
    PatchBackbone,
    assert_backbone_frozen,
)
from seal_tracker.config import (
    BackboneConfig,
    InferenceConfig,
    Point,
    RenderConfig,
    SealDetection,
)
from seal_tracker.heads import SealHeads, load_checkpoint
from seal_tracker.render import render_frame
from seal_tracker.video import (
    discover_videos,
    inspect_video,
    iter_video_frames,
    open_video_writer,
)


def _to_float32_numpy(array: Any) -> np.ndarray:
    if hasattr(array, "detach") and hasattr(array, "cpu"):
        return np.asarray(array.detach().cpu().numpy(), dtype=np.float32)
    return np.asarray(array, dtype=np.float32)


def _resize_map(grid: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    target_h, target_w = target_hw
    if grid.shape == (target_h, target_w):
        return grid
    return cv2.resize(grid, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def _select_plateau_center(xs: np.ndarray, ys: np.ndarray) -> tuple[int, int]:
    if len(ys) == 1:
        return int(xs[0]), int(ys[0])
    mean_x = float(xs.mean())
    mean_y = float(ys.mean())
    nearest = int(np.argmin((xs - mean_x) ** 2 + (ys - mean_y) ** 2))
    return int(xs[nearest]), int(ys[nearest])


def _extract_single_peak(
    heatmap_crop: np.ndarray,
    comp_mask_crop: np.ndarray,
    threshold: float,
    offset_xy: tuple[int, int],
) -> Point | None:
    finite_mask = comp_mask_crop & np.isfinite(heatmap_crop)
    masked = np.where(finite_mask, heatmap_crop, -1.0)
    best_val = float(masked.max())
    if not (math.isfinite(best_val) and best_val > 0.0 and best_val >= threshold):
        return None
    peak_ys, peak_xs = np.nonzero(finite_mask & (masked == best_val))
    rel_x, rel_y = _select_plateau_center(peak_xs, peak_ys)
    return (offset_xy[0] + rel_x, offset_xy[1] + rel_y)


def _extract_multi_peaks(
    heatmap_crop: np.ndarray,
    comp_mask_crop: np.ndarray,
    threshold: float,
    min_distance: int,
    max_peaks: int,
    offset_xy: tuple[int, int],
) -> tuple[Point, ...]:
    if max_peaks <= 0:
        return ()

    finite_mask = comp_mask_crop & np.isfinite(heatmap_crop)
    masked = np.where(finite_mask, heatmap_crop, 0.0).astype(np.float32)
    max_val = float(masked.max())
    if not (math.isfinite(max_val) and max_val > 0.0 and max_val >= threshold):
        return ()

    kernel = np.ones((3, 3), dtype=np.uint8)
    dilated = cv2.dilate(masked, kernel)
    is_peak = finite_mask & (masked > 0.0) & (masked >= threshold) & (masked >= dilated)
    if not is_peak.any():
        return ()

    num_peaks, peak_labels = cv2.connectedComponents(is_peak.astype(np.uint8), connectivity=8)
    candidates: list[tuple[float, int, int]] = []
    for peak_id in range(1, num_peaks):
        ys, xs = np.nonzero(peak_labels == peak_id)
        score = float(masked[ys, xs].max())
        cx, cy = _select_plateau_center(xs, ys)
        candidates.append((score, cy, cx))

    # Deterministic sort: highest probability first, then top-to-bottom, left-to-right.
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    min_dist_sq = float(min_distance * min_distance)
    accepted: list[tuple[int, int]] = []
    for _score, cy, cx in candidates:
        if all(
            (cx - px) * (cx - px) + (cy - py) * (cy - py) >= min_dist_sq
            for px, py in accepted
        ):
            accepted.append((cx, cy))
            if len(accepted) >= max_peaks:
                break

    ox, oy = offset_xy
    return tuple((ox + cx, oy + cy) for cx, cy in accepted)


def postprocess_predictions(
    mask_probs: Any,
    keypoint_heatmaps: Any,
    target_size: tuple[int, int],
    config: InferenceConfig | None = None,
) -> list[SealDetection]:
    """Convert `MaskHead` probabilities and 3-channel part heatmaps to native `SealDetection`s.

    Args:
        mask_probs: `(H_m, W_m)` or `(1, H_m, W_m)` seal mask probabilities in `[0, 1]`.
        keypoint_heatmaps: `(3, H_k, W_k)` heatmap probabilities for `[head, tail, flipper]`.
        target_size: Native frame dimensions `(height, width)`.
        config: Thresholding and NMS settings.
    """
    cfg = config if config is not None else InferenceConfig()
    target_h, target_w = int(target_size[0]), int(target_size[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target_size (height, width) must be positive, got {target_size}")

    mask_arr = _to_float32_numpy(mask_probs)
    if mask_arr.ndim == 3 and mask_arr.shape[0] == 1:
        mask_arr = mask_arr[0]
    if mask_arr.ndim != 2:
        raise ValueError(f"Expected 2D or (1, H, W) mask_probs, got shape {mask_arr.shape}")

    kp_arr = _to_float32_numpy(keypoint_heatmaps)
    if kp_arr.ndim != 3 or kp_arr.shape[0] < 3:
        raise ValueError(
            f"Expected (3, H, W) keypoint_heatmaps, got shape {kp_arr.shape}"
        )

    mask_full = _resize_map(mask_arr, (target_h, target_w))
    binary = (mask_full >= cfg.mask_threshold).astype(np.uint8)
    if not binary.any():
        return []

    head_full = _resize_map(kp_arr[0], (target_h, target_w))
    tail_full = _resize_map(kp_arr[1], (target_h, target_w))
    flipper_full = _resize_map(kp_arr[2], (target_h, target_w))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    ranked: list[tuple[float, int, SealDetection]] = []
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < cfg.min_mask_area:
            continue

        x0 = int(stats[label_id, cv2.CC_STAT_LEFT])
        y0 = int(stats[label_id, cv2.CC_STAT_TOP])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        x1 = x0 + bw
        y1 = y0 + bh

        comp_mask = labels == label_id
        comp_crop = comp_mask[y0:y1, x0:x1]
        confidence = float(np.clip(mask_full[comp_mask].mean(), 0.0, 1.0))

        head = _extract_single_peak(
            head_full[y0:y1, x0:x1],
            comp_crop,
            threshold=cfg.head_threshold,
            offset_xy=(x0, y0),
        )
        tail = _extract_single_peak(
            tail_full[y0:y1, x0:x1],
            comp_crop,
            threshold=cfg.tail_threshold,
            offset_xy=(x0, y0),
        )
        flippers = _extract_multi_peaks(
            flipper_full[y0:y1, x0:x1],
            comp_crop,
            threshold=cfg.flipper_threshold,
            min_distance=cfg.flipper_min_distance,
            max_peaks=cfg.max_flippers_per_seal,
            offset_xy=(x0, y0),
        )

        ranked.append(
            (
                confidence,
                area,
                SealDetection(
                    mask=comp_mask,
                    head=head,
                    tail=tail,
                    flippers=flippers,
                    confidence=confidence,
                ),
            )
        )

    ranked.sort(key=lambda item: (-item[0], -item[1]))
    return [det for _, _, det in ranked]


@dataclass(frozen=True)
class VideoPredictionSummary:
    """Summary metadata for a rendered output overlay video."""

    input_path: Path
    output_path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    total_detections: int


class SealVideoPredictor:
    """Stateless, memory-bounded frame-by-frame video predictor with zero cross-frame tracking."""

    def __init__(
        self,
        backbone: PatchBackbone,
        heads: SealHeads,
        *,
        inference_config: InferenceConfig | None = None,
        render_config: RenderConfig | None = None,
    ) -> None:
        if isinstance(backbone, nn.Module):
            assert_backbone_frozen(backbone)
        if backbone.hidden_size != heads.in_channels:
            raise ValueError(
                f"Backbone hidden_size ({backbone.hidden_size}) does not match "
                f"checkpoint heads.in_channels ({heads.in_channels})"
            )

        self.backbone = backbone
        self.device = getattr(backbone, "device", torch.device("cpu"))
        self.heads = heads.to(self.device)
        self.heads.eval()
        self.inference_config = (
            inference_config if inference_config is not None else InferenceConfig()
        )
        self.render_config = render_config if render_config is not None else RenderConfig()

    def predict_frames(self, frames_bgr: Sequence[np.ndarray]) -> list[list[SealDetection]]:
        """Run independent per-frame inference on a mini-batch of same-resolution BGR frames."""
        if not frames_bgr:
            return []

        with torch.no_grad():
            features = self.backbone.extract_patch_features(frames_bgr)
            outputs = self.heads(features)
            mask_probs = outputs.mask_probs.detach().cpu().numpy()  # (B, 1, H_m, W_m)
            kp_probs = torch.sigmoid(outputs.keypoint_logits).detach().cpu().numpy()  # (B, 3, H, W)

        batch_detections: list[list[SealDetection]] = []
        for idx, frame in enumerate(frames_bgr):
            h, w = int(frame.shape[0]), int(frame.shape[1])
            dets = postprocess_predictions(
                mask_probs[idx],
                kp_probs[idx],
                target_size=(h, w),
                config=self.inference_config,
            )
            batch_detections.append(dets)
        return batch_detections

    def predict_video(
        self,
        video_path: Path | str,
        output_path: Path | str,
    ) -> VideoPredictionSummary:
        """Stream a single MP4 through frozen DINOv3 + two heads and write native-res overlay."""
        in_path = Path(video_path)
        out_path = Path(output_path)
        if in_path.resolve() == out_path.resolve():
            raise ValueError(
                f"Output video path cannot be the same as input video path: {in_path}"
            )
        meta = inspect_video(in_path)

        width = meta.width
        height = meta.height
        frame_count = 0
        total_detections = 0

        def _write_video(tmp_mp4: Path) -> None:
            nonlocal width, height, frame_count, total_detections
            writer: cv2.VideoWriter | None = None
            batch_frames: list[np.ndarray] = []
            expected_shape: tuple[int, ...] | None = None

            def _flush_batch() -> None:
                nonlocal writer, width, height, frame_count, total_detections
                if not batch_frames:
                    return
                detections_batch = self.predict_frames(batch_frames)
                if writer is None:
                    height, width = int(batch_frames[0].shape[0]), int(batch_frames[0].shape[1])
                    writer = open_video_writer(tmp_mp4, width=width, height=height, fps=meta.fps)
                for frame_bgr, dets in zip(batch_frames, detections_batch, strict=True):
                    rendered = render_frame(frame_bgr, dets, self.render_config)
                    writer.write(rendered)
                    total_detections += len(dets)
                    frame_count += 1
                batch_frames.clear()

            try:
                for _idx, frame_bgr in iter_video_frames(in_path):
                    if expected_shape is None:
                        expected_shape = frame_bgr.shape
                    elif frame_bgr.shape != expected_shape:
                        raise RuntimeError(
                            f"Video {in_path} changed frame dimensions mid-stream from "
                            f"{expected_shape} to {frame_bgr.shape}"
                        )
                    batch_frames.append(frame_bgr)
                    if len(batch_frames) >= self.inference_config.batch_size:
                        _flush_batch()
                _flush_batch()
                if writer is None:
                    raise RuntimeError(f"Video yielded zero decodable frames: {in_path}")
            finally:
                if writer is not None:
                    writer.release()

        atomic_write_path(out_path, _write_video, suffix=".mp4")

        return VideoPredictionSummary(
            input_path=in_path,
            output_path=out_path,
            width=width,
            height=height,
            fps=meta.fps,
            frame_count=frame_count,
            total_detections=total_detections,
        )

    def predict_path(
        self,
        input_path: Path | str,
        out_path: Path | str,
        *,
        exclude: Sequence[str] | None = None,
        verbose: bool = True,
    ) -> list[VideoPredictionSummary]:
        """Process a single MP4 or directory of MP4s (with `--exclude` filtering)."""
        video_pairs, single_file_target = _plan_video_outputs(
            input_path,
            out_path,
            exclude=exclude,
        )
        if not single_file_target:
            Path(out_path).mkdir(parents=True, exist_ok=True)

        summaries: list[VideoPredictionSummary] = []
        for idx, (video, video_out) in enumerate(video_pairs, start=1):
            summary = self.predict_video(video, video_out)
            summaries.append(summary)
            if verbose:
                print(
                    f"[{idx}/{len(video_pairs)}] {video.name} -> {video_out} "
                    f"({summary.width}x{summary.height} @ {summary.fps:.2f} fps, "
                    f"{summary.frame_count} frames, {summary.total_detections} seal detections)"
                )
        return summaries


def _plan_video_outputs(
    input_path: Path | str,
    out_path: Path | str,
    *,
    exclude: Sequence[str] | None = None,
) -> tuple[list[tuple[Path, Path]], bool]:
    source = Path(input_path)
    target = Path(out_path)
    videos = discover_videos(source, exclude=exclude)
    if not videos:
        raise ValueError(f"No MP4 videos found to process under: {source}")

    single_file_target = (
        source.is_file() and target.suffix.lower() == ".mp4" and not target.is_dir()
    )
    if not single_file_target and target.exists() and not target.is_dir():
        raise ValueError(
            "Output path must be a directory (or an .mp4 file for single-video input), "
            f"got existing file: {target}"
        )
    video_pairs = [
        (video, target if single_file_target else (target / video.name))
        for video in videos
    ]
    for video, video_out in video_pairs:
        if video.resolve() == video_out.resolve():
            raise ValueError(
                f"Output video path cannot be the same as input video path: {video}"
            )
    return video_pairs, single_file_target


def handle_predict(args: argparse.Namespace) -> int:
    """CLI handler for `seal_tracker.cli predict`."""
    try:
        heads, meta = load_checkpoint(args.checkpoint, map_location="cpu")
        _plan_video_outputs(args.input, args.out, exclude=args.exclude)
        model_id = args.backbone if args.backbone is not None else str(meta["backbone_model_id"])
        max_long_side = int(meta["backbone_max_long_side"])
        backbone_cfg = BackboneConfig(model_id=model_id, max_long_side=max_long_side)
        backbone = FrozenDinoV3Backbone.from_pretrained(backbone_cfg)
        predictor = SealVideoPredictor(
            backbone=backbone,
            heads=heads,
            inference_config=InferenceConfig(),
            render_config=RenderConfig(),
        )
        summaries = predictor.predict_path(
            input_path=args.input,
            out_path=args.out,
            exclude=args.exclude,
        )
    except (FileNotFoundError, ValueError, RuntimeError, AssertionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Completed prediction for {len(summaries)} video(s).")
    return 0

