"""Native-resolution video discovery, metadata inspection, frame extraction, and MP4 writing."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_FALLBACK_FPS: float = 30.0
DEFAULT_VIDEO_CODECS: tuple[str, ...] = ("avc1", "mp4v")


@dataclass(frozen=True)
class VideoMetadata:
    """Decoded video stream metadata derived from actual frames."""

    path: Path
    width: int
    height: int
    fps: float
    frame_count: int


@dataclass(frozen=True)
class ExtractedFrameRecord:
    """Manifest entry linking an extracted PNG back to its source video frame."""

    filename: str
    source_video: str
    frame_index: int
    width: int
    height: int


def _is_mp4_file(path: Path) -> bool:
    return path.is_file() and not path.name.startswith(".") and path.suffix.lower() == ".mp4"


def discover_videos(
    input_path: Path | str,
    exclude: Sequence[str] | None = None,
) -> list[Path]:
    """Resolve a single MP4 or directory of MP4s with case-insensitive extension and exclusions."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input video path does not exist: {path}")

    excluded_names = {Path(name).name.casefold() for name in (exclude or ())}

    if path.is_file():
        if path.suffix.lower() != ".mp4":
            raise ValueError(f"Expected an MP4 video file, got: {path}")
        if path.name.casefold() in excluded_names:
            return []
        return [path]

    if not path.is_dir():
        raise ValueError(f"Input path must be a file or directory: {path}")

    videos = [
        child
        for child in sorted(path.iterdir(), key=lambda p: p.name)
        if _is_mp4_file(child) and child.name.casefold() not in excluded_names
    ]
    return videos


def _open_capture(video_path: Path) -> cv2.VideoCapture:
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1.0)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video for reading: {video_path}")
    return cap


def inspect_video(video_path: Path | str, *, exact_count: bool = False) -> VideoMetadata:
    """Inspect a video using its decoded frame dimensions rather than container headers."""
    path = Path(video_path)
    cap = _open_capture(path)
    try:
        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise RuntimeError(f"Video contains no decodable frames: {path}")

        height, width = int(first_frame.shape[0]), int(first_frame.shape[1])
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else DEFAULT_FALLBACK_FPS

        if exact_count:
            frame_count = 1
            while cap.grab():
                frame_count += 1
        else:
            reported = int(round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT))))
            if reported > 0:
                frame_count = reported
            else:
                frame_count = 1
                while cap.grab():
                    frame_count += 1

        return VideoMetadata(
            path=path,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
        )
    finally:
        cap.release()


def iter_video_frames(video_path: Path | str) -> Iterator[tuple[int, np.ndarray]]:
    """Yield `(frame_index, frame_bgr)` sequentially at native decoded resolution."""
    path = Path(video_path)
    cap = _open_capture(path)
    try:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield frame_idx, frame
            frame_idx += 1
    finally:
        cap.release()


def open_video_writer(
    out_path: Path | str,
    width: int,
    height: int,
    fps: float,
    codecs: Sequence[str] = DEFAULT_VIDEO_CODECS,
) -> cv2.VideoWriter:
    """Open an MP4 `cv2.VideoWriter` at exact native dimensions with codec fallback."""
    if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
        raise ValueError(f"width must be a positive int, got {width!r}")
    if not isinstance(height, int) or isinstance(height, bool) or height <= 0:
        raise ValueError(f"height must be a positive int, got {height!r}")
    if not (math.isfinite(fps) and fps > 0.0):
        raise ValueError(f"fps must be finite and positive, got {fps!r}")
    if not codecs:
        raise ValueError("codecs must contain at least one fourcc string")

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    for codec in codecs:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(target), fourcc, float(fps), (width, height))
        if writer.isOpened():
            return writer
        writer.release()

    raise RuntimeError(
        f"Failed to open VideoWriter for {target} ({width}x{height} @ {fps:.2f} fps) "
        f"with codecs {tuple(codecs)}"
    )


def compute_frame_quotas(frame_counts: Sequence[int], total_frames: int) -> list[int]:
    """Distribute `total_frames` evenly across videos while respecting each clip's frame count."""
    if not frame_counts:
        raise ValueError("frame_counts must not be empty")
    if total_frames <= 0:
        raise ValueError(f"total_frames must be positive, got {total_frames}")
    if any(c < 0 for c in frame_counts):
        raise ValueError(f"frame_counts must be non-negative, got {list(frame_counts)}")

    quotas = [0] * len(frame_counts)
    remaining = min(total_frames, sum(frame_counts))

    while remaining > 0:
        eligible = [idx for idx, cap in enumerate(frame_counts) if quotas[idx] < cap]
        if not eligible:
            break
        base_share, extra = divmod(remaining, len(eligible))
        if base_share == 0:
            for idx in eligible[:extra]:
                quotas[idx] += 1
                remaining -= 1
            break

        allocated = 0
        for pos, idx in enumerate(eligible):
            target_add = base_share + (1 if pos < extra else 0)
            available = frame_counts[idx] - quotas[idx]
            add = min(target_add, available)
            quotas[idx] += add
            allocated += add
        remaining -= allocated

    return quotas


def sample_frame_indices(frame_count: int, quota: int) -> list[int]:
    """Return `quota` uniformly spaced, sorted, unique frame indices in `[0, frame_count - 1]`."""
    if frame_count < 0:
        raise ValueError(f"frame_count must be non-negative, got {frame_count}")
    if quota < 0:
        raise ValueError(f"quota must be non-negative, got {quota}")
    if quota == 0 or frame_count == 0:
        return []
    if quota >= frame_count:
        return list(range(frame_count))
    if quota == 1:
        return [frame_count // 2]

    raw = np.linspace(0, frame_count - 1, num=quota)
    indices = [int(round(float(val))) for val in raw]
    # Guarantee strictly increasing unique indices within bounds.
    unique: list[int] = []
    for idx in indices:
        candidate = max(idx, (unique[-1] + 1) if unique else 0)
        if candidate >= frame_count:
            break
        unique.append(candidate)
    return unique


def _sanitize_stem(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return cleaned or "video"


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def extract_frames(
    videos: Sequence[Path | str],
    num_frames: int,
    out_dir: Path | str,
    *,
    manifest_name: str = "manifest.json",
) -> list[ExtractedFrameRecord]:
    """Extract `num_frames` native-resolution PNGs evenly across `videos` and write a manifest."""
    if not videos:
        raise ValueError("At least one input video path is required")
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")

    video_paths = [Path(v) for v in videos]
    metas = [inspect_video(path, exact_count=True) for path in video_paths]
    quotas = compute_frame_quotas([meta.frame_count for meta in metas], num_frames)

    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records: list[ExtractedFrameRecord] = []
    global_idx = 0

    for meta, quota in zip(metas, quotas, strict=True):
        target_indices = set(sample_frame_indices(meta.frame_count, quota))
        if not target_indices:
            continue
        safe_stem = _sanitize_stem(meta.path.stem)
        max_target = max(target_indices)

        for frame_idx, frame_bgr in iter_video_frames(meta.path):
            if frame_idx in target_indices:
                filename = f"{global_idx:04d}_{safe_stem}_f{frame_idx:06d}.png"
                out_file = output_dir / filename
                ok = cv2.imwrite(str(out_file), frame_bgr)
                if not ok:
                    raise RuntimeError(f"Failed to write extracted PNG frame: {out_file}")
                height, width = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
                records.append(
                    ExtractedFrameRecord(
                        filename=filename,
                        source_video=meta.path.name,
                        frame_index=frame_idx,
                        width=width,
                        height=height,
                    )
                )
                global_idx += 1
            if frame_idx >= max_target:
                break

    manifest = {
        "schema_version": 1,
        "total_frames": len(records),
        "videos": [
            {
                "name": meta.path.name,
                "width": meta.width,
                "height": meta.height,
                "fps": meta.fps,
                "frame_count": meta.frame_count,
                "extracted_frames": quota,
            }
            for meta, quota in zip(metas, quotas, strict=True)
        ],
        "frames": [asdict(rec) for rec in records],
    }
    _write_json_atomic(output_dir / manifest_name, manifest)
    return records


def handle_extract_frames(args: argparse.Namespace) -> int:
    """CLI handler for `seal_tracker.cli extract-frames`."""
    try:
        records = extract_frames(
            videos=args.videos,
            num_frames=args.num_frames,
            out_dir=args.out,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Extracted {len(records)} frames to {args.out}")
    return 0
