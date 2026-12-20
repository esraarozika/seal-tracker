"""Unit tests for pure-CPU mask thresholding, connected components, and keypoint extraction."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from seal_tracker.backbone import FrozenDinoV3Backbone
from seal_tracker.cli import main
from seal_tracker.config import BackboneConfig, HeadConfig, InferenceConfig, RenderConfig
from seal_tracker.detector import SealVideoPredictor, postprocess_predictions
from seal_tracker.heads import SealHeads, save_checkpoint
from seal_tracker.video import inspect_video, iter_video_frames, open_video_writer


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


class _DummyBackboneModel(nn.Module):
    def __init__(self, hidden_size: int = 24, patch_size: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            patch_size=patch_size,
            num_register_tokens=2,
        )
        self.conv = nn.Conv2d(3, hidden_size, kernel_size=patch_size, stride=patch_size)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        grid = self.conv(pixel_values)
        bsz, ch, hp, wp = grid.shape
        patches = grid.flatten(2).transpose(1, 2)
        prefix = torch.zeros(bsz, 3, ch, device=pixel_values.device, dtype=pixel_values.dtype)
        return SimpleNamespace(last_hidden_state=torch.cat([prefix, patches], dim=1))


def _write_test_clip(path: Path, width: int, height: int, fps: float, num_frames: int) -> None:
    writer = open_video_writer(path, width=width, height=height, fps=fps)
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), (90, 110, 60), dtype=np.uint8)
            cv2.circle(frame, (width // 2, height // 2), min(width, height) // 6, (30, 30, 30), -1)
            cv2.putText(
                frame,
                str(i),
                (width - 40, height - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
            writer.write(frame)
    finally:
        writer.release()


def test_seal_video_predictor_preserves_native_dims_fps_and_frame_count(tmp_path: Path) -> None:
    in_vid = tmp_path / "portrait iPhone clip.mp4"
    out_vid = tmp_path / "rendered" / "portrait iPhone clip.mp4"
    _write_test_clip(in_vid, width=180, height=320, fps=24.0, num_frames=7)

    backbone = FrozenDinoV3Backbone.from_model(
        _DummyBackboneModel(hidden_size=24),
        config=BackboneConfig(max_long_side=160, device="cpu", dtype="float32"),
    )
    heads = SealHeads(in_channels=24, config=HeadConfig(proj_dim=16, hidden_dim=16))
    predictor = SealVideoPredictor(
        backbone=backbone,
        heads=heads,
        inference_config=InferenceConfig(batch_size=3),
        render_config=RenderConfig(show_legend=True),
    )

    summary = predictor.predict_video(in_vid, out_vid)

    assert out_vid.is_file()
    assert summary.width == 180
    assert summary.height == 320
    assert summary.frame_count == 7
    assert summary.fps == pytest.approx(24.0, rel=0.05)

    meta = inspect_video(out_vid, exact_count=True)
    assert meta.width == 180
    assert meta.height == 320
    assert meta.frame_count == 7
    assert meta.fps == pytest.approx(24.0, rel=0.05)

    # Confirm legend/overlay actually modified pixels relative to raw source
    in_first = next(iter(iter_video_frames(in_vid)))[1]
    out_first = next(iter(iter_video_frames(out_vid)))[1]
    assert not np.array_equal(in_first, out_first)


def test_cli_predict_handles_single_video_and_directory_with_exclude(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    videos_dir = tmp_path / "Seal-Vid"
    videos_dir.mkdir()
    _write_test_clip(videos_dir / "00272 gerade.mp4", width=320, height=180, fps=25.0, num_frames=4)
    _write_test_clip(videos_dir / "DJI_0059.MP4", width=320, height=180, fps=30.0, num_frames=4)
    _write_test_clip(videos_dir / "DJI_0001.MP4", width=320, height=180, fps=30.0, num_frames=5)
    _write_test_clip(videos_dir / "00286 bogen.mp4", width=180, height=320, fps=24.0, num_frames=6)

    ckpt_path = tmp_path / "artifacts" / "heads.pt"
    heads = SealHeads(in_channels=24, config=HeadConfig(proj_dim=16, hidden_dim=16))
    save_checkpoint(
        heads,
        ckpt_path,
        backbone_config=BackboneConfig(
            model_id="dummy/dinov3-tiny",
            max_long_side=160,
            device="cpu",
            dtype="float32",
        ),
    )

    def _fake_from_pretrained(cfg: BackboneConfig) -> FrozenDinoV3Backbone:
        return FrozenDinoV3Backbone.from_model(
            _DummyBackboneModel(hidden_size=24),
            config=BackboneConfig(
                model_id=cfg.model_id,
                max_long_side=cfg.max_long_side,
                device="cpu",
                dtype="float32",
            ),
        )

    monkeypatch.setattr(
        FrozenDinoV3Backbone,
        "from_pretrained",
        staticmethod(_fake_from_pretrained),
    )

    # 1. Directory prediction with --exclude (spaces + mixed case)
    out_dir = tmp_path / "outputs"
    code = main(
        [
            "predict",
            "--input",
            str(videos_dir),
            "--exclude",
            "00272 gerade.mp4",
            "DJI_0059.MP4",
            "--checkpoint",
            str(ckpt_path),
            "--out",
            str(out_dir),
        ]
    )
    assert code == 0
    produced = sorted(p.name for p in out_dir.iterdir() if p.is_file())
    assert produced == ["00286 bogen.mp4", "DJI_0001.MP4"]

    meta_portrait = inspect_video(out_dir / "00286 bogen.mp4", exact_count=True)
    assert (meta_portrait.width, meta_portrait.height, meta_portrait.frame_count) == (180, 320, 6)
    meta_dji = inspect_video(out_dir / "DJI_0001.MP4", exact_count=True)
    assert (meta_dji.width, meta_dji.height, meta_dji.frame_count) == (320, 180, 5)

    # 2. Single-file prediction writing to explicit MP4 path
    single_out = tmp_path / "single" / "result.mp4"
    code_single = main(
        [
            "predict",
            "--input",
            str(videos_dir / "00286 bogen.mp4"),
            "--checkpoint",
            str(ckpt_path),
            "--out",
            str(single_out),
        ]
    )
    assert code_single == 0
    assert single_out.is_file()
    meta_single = inspect_video(single_out, exact_count=True)
    assert (meta_single.width, meta_single.height, meta_single.frame_count) == (180, 320, 6)
