"""Unit tests for pure-CPU mask thresholding, connected components, and keypoint extraction."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from seal_tracker.config import InferenceConfig
from seal_tracker.detector import postprocess_predictions


def _gaussian_blob(
    height: int,
    width: int,
    cx: float,
    cy: float,
    sigma: float = 3.0,
    peak: float = 1.0,
) -> np.ndarray:
    xs = np.arange(width, dtype=np.float32)[None, :]
    ys = np.arange(height, dtype=np.float32)[:, None]
    return (peak * np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma * sigma))).astype(
        np.float32
    )


def test_postprocess_separates_two_seals_drops_glare_speck_and_ignores_outside_peaks() -> None:
    h, w = 180, 320
    mask_probs = np.zeros((h, w), dtype=np.float32)
    # Seal A (left): 40x80 = 3200 px
    mask_probs[50:90, 30:110] = 0.92
    # Seal B (right): 50x70 = 3500 px
    mask_probs[100:150, 200:270] = 0.85
    # Glare speck: 5x5 = 25 px (< min_mask_area=100)
    mask_probs[10:15, 290:295] = 0.99

    kp = np.zeros((3, h, w), dtype=np.float32)
    # Seal A keypoints: head (45, 70), tail (100, 70), 2 flippers (65, 58) & (70, 84)
    kp[0] = np.maximum(kp[0], _gaussian_blob(h, w, 45, 70, sigma=2.5, peak=0.95))
    kp[1] = np.maximum(kp[1], _gaussian_blob(h, w, 100, 70, sigma=2.5, peak=0.90))
    kp[2] = np.maximum(kp[2], _gaussian_blob(h, w, 65, 58, sigma=2.5, peak=0.88))
    kp[2] = np.maximum(kp[2], _gaussian_blob(h, w, 70, 84, sigma=2.5, peak=0.82))

    # Seal B keypoints: occluded head (below threshold), visible tail (255, 125), 1 flipper
    kp[0] = np.maximum(kp[0], _gaussian_blob(h, w, 215, 125, sigma=2.5, peak=0.12))
    kp[1] = np.maximum(kp[1], _gaussian_blob(h, w, 255, 125, sigma=2.5, peak=0.80))
    kp[2] = np.maximum(kp[2], _gaussian_blob(h, w, 230, 140, sigma=2.5, peak=0.75))

    # Strong spurious head/flipper activations OUTSIDE any seal mask must be ignored
    kp[0] = np.maximum(kp[0], _gaussian_blob(h, w, 155, 20, sigma=2.5, peak=0.99))
    kp[2] = np.maximum(kp[2], _gaussian_blob(h, w, 155, 160, sigma=2.5, peak=0.99))

    cfg = InferenceConfig(
        mask_threshold=0.5,
        min_mask_area=100,
        head_threshold=0.3,
        tail_threshold=0.3,
        flipper_threshold=0.3,
        flipper_min_distance=12,
        max_flippers_per_seal=4,
    )
    detections = postprocess_predictions(mask_probs, kp, target_size=(h, w), config=cfg)

    assert len(detections) == 2
    # Sorted by descending confidence -> Seal A first, Seal B second
    det_a, det_b = detections
    assert det_a.mask.shape == (h, w)
    assert det_a.mask.dtype == np.bool_
    assert int(det_a.mask.sum()) == 3200
    assert det_a.head == (45, 70)
    assert det_a.tail == (100, 70)
    assert len(det_a.flippers) == 2
    assert set(det_a.flippers) == {(65, 58), (70, 84)}
    assert det_a.confidence == pytest.approx(0.92, abs=1e-3)

    assert int(det_b.mask.sum()) == 3500
    assert det_b.head is None
    assert det_b.tail == (255, 125)
    assert det_b.flippers == ((230, 140),)

    # Every extracted point strictly lies inside its own seal mask
    for det in detections:
        if det.head is not None:
            assert det.mask[det.head[1], det.head[0]]
        if det.tail is not None:
            assert det.mask[det.tail[1], det.tail[0]]
        for fx, fy in det.flippers:
            assert det.mask[fy, fx]


def test_postprocess_returns_empty_list_when_mask_below_threshold() -> None:
    mask_probs = np.full((64, 96), 0.35, dtype=np.float32)
    kp = np.ones((3, 64, 96), dtype=np.float32)
    detections = postprocess_predictions(
        mask_probs,
        kp,
        target_size=(128, 192),
        config=InferenceConfig(mask_threshold=0.5),
    )
    assert detections == []


def test_postprocess_enforces_flipper_nms_distance_and_max_flipper_cap() -> None:
    h, w = 120, 160
    mask_probs = np.zeros((h, w), dtype=np.float32)
    mask_probs[20:100, 20:140] = 0.9

    kp = np.zeros((3, h, w), dtype=np.float32)
    # Two very close peaks (6 px apart < flipper_min_distance=15) -> should merge to strongest
    kp[2] = np.maximum(kp[2], _gaussian_blob(h, w, 50, 50, sigma=1.5, peak=0.95))
    kp[2] = np.maximum(kp[2], _gaussian_blob(h, w, 56, 50, sigma=1.5, peak=0.70))
    # Two well-separated additional peaks
    kp[2] = np.maximum(kp[2], _gaussian_blob(h, w, 90, 50, sigma=1.5, peak=0.85))
    kp[2] = np.maximum(kp[2], _gaussian_blob(h, w, 120, 75, sigma=1.5, peak=0.65))

    cfg = InferenceConfig(
        min_mask_area=50,
        flipper_threshold=0.3,
        flipper_min_distance=15,
        max_flippers_per_seal=2,
    )
    detections = postprocess_predictions(mask_probs, kp, target_size=(h, w), config=cfg)

    assert len(detections) == 1
    assert len(detections[0].flippers) == 2
    assert detections[0].flippers[0] == (50, 50)
    assert detections[0].flippers[1] == (90, 50)


def test_postprocess_accepts_torch_tensors_and_upscales_to_portrait_resolution() -> None:
    # Low-res head output (48x27) upscaled to portrait native target (360x200)
    mask_t = torch.zeros(1, 48, 27, dtype=torch.float32)
    mask_t[0, 12:36, 6:21] = 0.9
    kp_t = torch.zeros(3, 48, 27, dtype=torch.float32)
    kp_t[0, 16, 13] = 0.95
    kp_t[1, 32, 13] = 0.85

    detections = postprocess_predictions(
        mask_t,
        kp_t,
        target_size=(360, 200),
        config=InferenceConfig(min_mask_area=100),
    )
    assert len(detections) == 1
    det = detections[0]
    assert det.mask.shape == (360, 200)
    assert det.head is not None
    assert det.tail is not None
    # Head should be higher (smaller y) than tail in portrait coordinates
    assert det.head[1] < det.tail[1]
    assert det.mask[det.head[1], det.head[0]]
    assert det.mask[det.tail[1], det.tail[0]]
