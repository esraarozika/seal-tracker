"""Unit tests for native-resolution video I/O, discovery, and frame extraction."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from seal_tracker.cli import main
from seal_tracker.video import (
    compute_frame_quotas,
    discover_videos,
    extract_frames,
    inspect_video,
    iter_video_frames,
    open_video_writer,
    sample_frame_indices,
)


def _create_synthetic_video(
    path: Path,
    width: int,
    height: int,
    fps: float,
    num_frames: int,
) -> None:
    """Write a deterministic synthetic MP4 with frame index encoded in pixel values."""
    writer = open_video_writer(path, width=width, height=height, fps=fps)
    try:
        for idx in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = (idx * 7) % 256
            frame[:, :, 1] = (idx * 13 + 40) % 256
            frame[:, :, 2] = 180
            writer.write(frame)
    finally:
        writer.release()


def test_discover_videos_handles_spaces_mixed_casing_and_exclude(tmp_path: Path) -> None:
    (tmp_path / "00272 gerade.mp4").write_bytes(b"fake")
    (tmp_path / "DJI_0059.MP4").write_bytes(b"fake")
    (tmp_path / "DJI_0001.MP4").write_bytes(b"fake")
    (tmp_path / "00286 bogen.mp4").write_bytes(b"fake")
    (tmp_path / ".DS_Store").write_bytes(b"junk")
    (tmp_path / "._DJI_0001.MP4").write_bytes(b"mac-dotfile")
    (tmp_path / "notes.txt").write_text("ignore me")

    all_videos = discover_videos(tmp_path)
    assert [p.name for p in all_videos] == [
        "00272 gerade.mp4",
        "00286 bogen.mp4",
        "DJI_0001.MP4",
        "DJI_0059.MP4",
    ]

    filtered = discover_videos(
        tmp_path,
        exclude=["00272 gerade.mp4", "dji_0059.mp4"],
    )
    assert [p.name for p in filtered] == [
        "00286 bogen.mp4",
        "DJI_0001.MP4",
    ]


def test_discover_videos_accepts_single_file_and_rejects_invalid(tmp_path: Path) -> None:
    video_file = tmp_path / "00272 gerade.mp4"
    video_file.write_bytes(b"fake")
    text_file = tmp_path / "readme.txt"
    text_file.write_text("not a video")

    assert discover_videos(video_file) == [video_file]

    with pytest.raises(FileNotFoundError):
        discover_videos(tmp_path / "missing.mp4")

    with pytest.raises(ValueError, match="MP4"):
        discover_videos(text_file)


@pytest.mark.parametrize(
    ("width", "height", "fps", "num_frames"),
    [
        (640, 360, 24.0, 12),
        (360, 640, 30.0, 10),
        (480, 480, 15.0, 8),
    ],
)
def test_video_writer_and_reader_roundtrip_varied_resolutions(
    tmp_path: Path,
    width: int,
    height: int,
    fps: float,
    num_frames: int,
) -> None:
    out_path = tmp_path / f"clip {width}x{height}.mp4"
    _create_synthetic_video(out_path, width=width, height=height, fps=fps, num_frames=num_frames)

    meta = inspect_video(out_path)
    assert meta.path == out_path
    assert meta.width == width
    assert meta.height == height
    assert meta.fps == pytest.approx(fps, rel=0.05)
    assert meta.frame_count == num_frames

    frames = list(iter_video_frames(out_path))
    assert len(frames) == num_frames
    assert [idx for idx, _ in frames] == list(range(num_frames))
    assert frames[0][1].shape == (height, width, 3)


def test_open_video_writer_validates_arguments(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="width"):
        open_video_writer(tmp_path / "bad.mp4", width=0, height=360, fps=30.0)
    with pytest.raises(ValueError, match="height"):
        open_video_writer(tmp_path / "bad.mp4", width=640, height=-1, fps=30.0)
    with pytest.raises(ValueError, match="fps"):
        open_video_writer(tmp_path / "bad.mp4", width=640, height=360, fps=0.0)


def test_compute_frame_quotas_distributes_evenly_and_respects_short_clips() -> None:
    assert compute_frame_quotas([300, 300, 900], 100) == [34, 33, 33]
    assert compute_frame_quotas([5, 50, 50], 25) == [5, 10, 10]
    assert compute_frame_quotas([4, 6], 20) == [4, 6]

    with pytest.raises(ValueError, match="total_frames"):
        compute_frame_quotas([10, 10], 0)
    with pytest.raises(ValueError, match="empty"):
        compute_frame_quotas([], 10)


def test_sample_frame_indices_is_uniform_unique_and_in_bounds() -> None:
    indices = sample_frame_indices(frame_count=100, quota=5)
    assert indices == [0, 25, 50, 74, 99] or (
        len(indices) == 5
        and indices[0] == 0
        and indices[-1] == 99
        and indices == sorted(set(indices))
    )
    assert sample_frame_indices(frame_count=10, quota=1) == [5]
    assert sample_frame_indices(frame_count=10, quota=0) == []


def test_extract_frames_distributes_across_mixed_videos_and_writes_manifest(
    tmp_path: Path,
) -> None:
    vid_a = tmp_path / "00272 gerade.mp4"
    vid_b = tmp_path / "DJI_0059.MP4"
    vid_c = tmp_path / "portrait_clip.mp4"

    _create_synthetic_video(vid_a, width=320, height=180, fps=25.0, num_frames=18)
    _create_synthetic_video(vid_b, width=400, height=240, fps=30.0, num_frames=20)
    _create_synthetic_video(vid_c, width=180, height=320, fps=24.0, num_frames=15)

    out_dir = tmp_path / "frames"
    records = extract_frames([vid_a, vid_b, vid_c], num_frames=10, out_dir=out_dir)

    assert len(records) == 10
    per_video_counts: dict[str, int] = {}
    for rec in records:
        per_video_counts[rec.source_video] = per_video_counts.get(rec.source_video, 0) + 1
        img = cv2.imread(str(out_dir / rec.filename))
        assert img is not None
        assert img.shape[:2] == (rec.height, rec.width)

    assert per_video_counts == {
        "00272 gerade.mp4": 4,
        "DJI_0059.MP4": 3,
        "portrait_clip.mp4": 3,
    }

    manifest_path = out_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["total_frames"] == 10
    assert len(manifest["frames"]) == 10
    assert manifest["frames"][0]["source_video"] == "00272 gerade.mp4"
    assert manifest["frames"][0]["width"] == 320
    assert manifest["frames"][0]["height"] == 180


def test_cli_extract_frames_runs_end_to_end(tmp_path: Path) -> None:
    vid_a = tmp_path / "00272 gerade.mp4"
    vid_b = tmp_path / "DJI_0059.MP4"
    _create_synthetic_video(vid_a, width=320, height=180, fps=25.0, num_frames=10)
    _create_synthetic_video(vid_b, width=320, height=180, fps=30.0, num_frames=10)
    out_dir = tmp_path / "out_frames"

    exit_code = main(
        [
            "extract-frames",
            "--videos",
            str(vid_a),
            str(vid_b),
            "--num-frames",
            "6",
            "--out",
            str(out_dir),
        ]
    )

    assert exit_code == 0
    pngs = sorted(out_dir.glob("*.png"))
    assert len(pngs) == 6
    assert (out_dir / "manifest.json").is_file()


def test_extract_frames_manifest_records_actual_extracted_count_when_stream_truncates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from seal_tracker import video as video_mod

    vid = tmp_path / "clip.mp4"
    _create_synthetic_video(vid, width=160, height=96, fps=24.0, num_frames=10)

    # Simulate a stream where read() stops after 2 frames despite 10 reported frames
    orig_iter = video_mod.iter_video_frames

    def _truncated_iter(path: Path | str):
        for idx, frame in orig_iter(path):
            if idx >= 2:
                break
            yield idx, frame

    monkeypatch.setattr(video_mod, "iter_video_frames", _truncated_iter)

    out_dir = tmp_path / "frames_trunc"
    records = extract_frames([vid], num_frames=5, out_dir=out_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))

    assert len(records) == 1  # only frame 0 matched target indices [0, 2, 4, 7, 9]
    assert manifest["total_frames"] == len(records)
    assert manifest["videos"][0]["extracted_frames"] == len(records)


def test_open_video_writer_falls_back_to_next_codec_and_raises_when_all_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempted_fourccs: list[int] = []
    released_count = 0

    class _FakeWriter:
        def __init__(self, opened: bool) -> None:
            self._opened = opened

        def isOpened(self) -> bool:
            return self._opened

        def release(self) -> None:
            nonlocal released_count
            released_count += 1

    mp4v_fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    def _fallback_writer(_path: str, fourcc: int, _fps: float, _size: tuple[int, int]) -> object:
        attempted_fourccs.append(fourcc)
        return _FakeWriter(opened=(fourcc == mp4v_fourcc))

    monkeypatch.setattr(cv2, "VideoWriter", _fallback_writer)

    writer = open_video_writer(
        tmp_path / "fallback.mp4",
        width=320,
        height=180,
        fps=24.0,
        codecs=("avc1", "mp4v"),
    )
    assert writer.isOpened()
    assert attempted_fourccs == [cv2.VideoWriter_fourcc(*"avc1"), mp4v_fourcc]
    assert released_count == 1  # first failed writer was cleanly released

    # When every codec fails to open, raise RuntimeError and release all attempts
    attempted_fourccs.clear()
    released_count = 0
    monkeypatch.setattr(
        cv2,
        "VideoWriter",
        lambda *_args, **_kwargs: _FakeWriter(opened=False),
    )
    with pytest.raises(RuntimeError, match="avc1.*mp4v"):
        open_video_writer(
            tmp_path / "fail.mp4",
            width=320,
            height=180,
            fps=24.0,
            codecs=("avc1", "mp4v"),
        )
    assert released_count == 2

