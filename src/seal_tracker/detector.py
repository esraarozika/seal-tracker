"""Pure-CPU mask/keypoint post-processing and end-to-end seal video inference."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from seal_tracker.config import InferenceConfig, Point, SealDetection


def _to_float32_numpy(array: Any) -> np.ndarray:
    if hasattr(array, "detach") and hasattr(array, "cpu"):
        return np.asarray(array.detach().cpu().numpy(), dtype=np.float32)
    return np.asarray(array, dtype=np.float32)


def _resize_map(grid: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    target_h, target_w = target_hw
    if grid.shape == (target_h, target_w):
        return grid
    return cv2.resize(grid, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def _extract_single_peak(
    heatmap_crop: np.ndarray,
    comp_mask_crop: np.ndarray,
    threshold: float,
    offset_xy: tuple[int, int],
) -> Point | None:
    masked = np.where(comp_mask_crop, heatmap_crop, -1.0)
    flat_idx = int(np.argmax(masked))
    best_val = float(masked.ravel()[flat_idx])
    if best_val < threshold:
        return None
    rel_y, rel_x = divmod(flat_idx, heatmap_crop.shape[1])
    return (offset_xy[0] + int(rel_x), offset_xy[1] + int(rel_y))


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

    masked = np.where(comp_mask_crop, heatmap_crop, 0.0).astype(np.float32)
    if float(masked.max()) < threshold:
        return ()

    kernel = np.ones((3, 3), dtype=np.uint8)
    dilated = cv2.dilate(masked, kernel)
    is_peak = comp_mask_crop & (masked >= threshold) & (masked >= dilated)
    ys, xs = np.nonzero(is_peak)
    if len(ys) == 0:
        return ()

    scores = masked[ys, xs]
    # Deterministic sort: highest probability first, then top-to-bottom, left-to-right.
    order = sorted(
        range(len(scores)),
        key=lambda i: (-float(scores[i]), int(ys[i]), int(xs[i])),
    )

    min_dist_sq = float(min_distance * min_distance)
    accepted: list[tuple[int, int]] = []
    for idx in order:
        cx = int(xs[idx])
        cy = int(ys[idx])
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
