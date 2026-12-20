"""Structured annotation schema, validation, atomic JSON I/O, and mask rasterization."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from seal_tracker.config import Point

ANNOTATION_SCHEMA_VERSION: int = 1


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_point(raw: Any, label: str) -> Point:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"{label} must be an (x, y) 2-element sequence, got {raw!r}")
    x, y = raw[0], raw[1]
    if not (_is_strict_int(x) and _is_strict_int(y)):
        raise ValueError(f"{label} coordinates must be integers, got {raw!r}")
    return (x, y)


def _validate_point_in_bounds(point: Point, width: int, height: int, label: str) -> None:
    if not isinstance(point, tuple) or len(point) != 2:
        raise ValueError(f"{label} must be a 2-tuple of ints, got {point!r}")
    x, y = point
    if not (_is_strict_int(x) and _is_strict_int(y)):
        raise ValueError(f"{label} coordinates must be integers, got {point!r}")
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(
            f"{label} coordinate ({x}, {y}) is out of bounds for frame size {width}x{height}"
        )


@dataclass(frozen=True)
class SealAnnotation:
    """Single manually annotated seal with polygon outline and optional body-part dots."""

    polygon: tuple[Point, ...]
    head: Point | None = None
    tail: Point | None = None
    flippers: tuple[Point, ...] = ()

    def __post_init__(self) -> None:
        if len(self.polygon) < 3:
            raise ValueError(
                f"Seal polygon must have at least 3 vertices, got {len(self.polygon)}"
            )
        for idx, pt in enumerate(self.polygon):
            if not (
                isinstance(pt, tuple)
                and len(pt) == 2
                and _is_strict_int(pt[0])
                and _is_strict_int(pt[1])
            ):
                raise ValueError(f"polygon[{idx}] must be an (int, int) tuple, got {pt!r}")
        if self.head is not None and not (
            isinstance(self.head, tuple)
            and len(self.head) == 2
            and _is_strict_int(self.head[0])
            and _is_strict_int(self.head[1])
        ):
            raise ValueError(f"head must be an (int, int) tuple or None, got {self.head!r}")
        if self.tail is not None and not (
            isinstance(self.tail, tuple)
            and len(self.tail) == 2
            and _is_strict_int(self.tail[0])
            and _is_strict_int(self.tail[1])
        ):
            raise ValueError(f"tail must be an (int, int) tuple or None, got {self.tail!r}")
        for idx, pt in enumerate(self.flippers):
            if not (
                isinstance(pt, tuple)
                and len(pt) == 2
                and _is_strict_int(pt[0])
                and _is_strict_int(pt[1])
            ):
                raise ValueError(f"flippers[{idx}] must be an (int, int) tuple, got {pt!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "polygon": [[x, y] for x, y in self.polygon],
            "head": [self.head[0], self.head[1]] if self.head is not None else None,
            "tail": [self.tail[0], self.tail[1]] if self.tail is not None else None,
            "flippers": [[x, y] for x, y in self.flippers],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SealAnnotation:
        if not isinstance(data, Mapping):
            raise ValueError(f"Seal record must be a JSON object, got {type(data).__name__}")
        raw_polygon = data.get("polygon")
        if not isinstance(raw_polygon, list):
            raise ValueError("Seal record must contain a 'polygon' list")
        polygon = tuple(_parse_point(pt, f"polygon[{i}]") for i, pt in enumerate(raw_polygon))

        raw_head = data.get("head")
        head = None if raw_head is None else _parse_point(raw_head, "head")

        raw_tail = data.get("tail")
        tail = None if raw_tail is None else _parse_point(raw_tail, "tail")

        raw_flippers = data.get("flippers", [])
        if not isinstance(raw_flippers, list):
            raise ValueError("Seal 'flippers' field must be a list")
        flippers = tuple(_parse_point(pt, f"flippers[{i}]") for i, pt in enumerate(raw_flippers))

        return cls(polygon=polygon, head=head, tail=tail, flippers=flippers)


@dataclass(frozen=True)
class FrameAnnotation:
    """All annotated seals for a single extracted frame (empty `seals` = hard negative)."""

    frame: str
    width: int
    height: int
    seals: tuple[SealAnnotation, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.frame, str) or not self.frame.strip():
            raise ValueError(f"frame filename must be a non-empty string, got {self.frame!r}")
        if not _is_strict_int(self.width) or self.width <= 0:
            raise ValueError(f"width must be a positive integer, got {self.width!r}")
        if not _is_strict_int(self.height) or self.height <= 0:
            raise ValueError(f"height must be a positive integer, got {self.height!r}")
        for seal_idx, seal in enumerate(self.seals):
            validate_seal_annotation(seal, self.width, self.height, prefix=f"seals[{seal_idx}]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "width": self.width,
            "height": self.height,
            "seals": [seal.to_dict() for seal in self.seals],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FrameAnnotation:
        if not isinstance(data, Mapping):
            raise ValueError(f"Frame record must be a JSON object, got {type(data).__name__}")
        raw_seals = data.get("seals", [])
        if not isinstance(raw_seals, list):
            raise ValueError("Frame 'seals' field must be a list")
        return cls(
            frame=data.get("frame", ""),
            width=data.get("width", 0),
            height=data.get("height", 0),
            seals=tuple(SealAnnotation.from_dict(item) for item in raw_seals),
        )


@dataclass(frozen=True)
class AnnotationDataset:
    """Top-level container serialized to `train_annotations.json`."""

    schema_version: int = ANNOTATION_SCHEMA_VERSION
    frames: tuple[FrameAnnotation, ...] = ()

    def __post_init__(self) -> None:
        validate_dataset(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "frames": [frame.to_dict() for frame in self.frames],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AnnotationDataset:
        if not isinstance(data, Mapping):
            raise ValueError(f"Dataset root must be a JSON object, got {type(data).__name__}")
        schema_version = data.get("schema_version")
        if not _is_strict_int(schema_version):
            raise ValueError(f"Invalid schema_version: {schema_version!r}")
        raw_frames = data.get("frames")
        if not isinstance(raw_frames, list):
            raise ValueError("Dataset must contain a 'frames' list")
        return cls(
            schema_version=schema_version,
            frames=tuple(FrameAnnotation.from_dict(item) for item in raw_frames),
        )


def validate_seal_annotation(
    seal: SealAnnotation,
    width: int,
    height: int,
    *,
    prefix: str = "seal",
) -> None:
    """Validate that a seal polygon and keypoints lie strictly within `[0, W) x [0, H)`."""
    if len(seal.polygon) < 3:
        raise ValueError(f"{prefix}.polygon must have at least 3 vertices")
    for idx, pt in enumerate(seal.polygon):
        _validate_point_in_bounds(pt, width, height, f"{prefix}.polygon[{idx}]")
    if seal.head is not None:
        _validate_point_in_bounds(seal.head, width, height, f"{prefix}.head")
    if seal.tail is not None:
        _validate_point_in_bounds(seal.tail, width, height, f"{prefix}.tail")
    for idx, pt in enumerate(seal.flippers):
        _validate_point_in_bounds(pt, width, height, f"{prefix}.flippers[{idx}]")


def validate_dataset(dataset: AnnotationDataset) -> None:
    """Validate dataset schema version, per-frame bounds, and frame uniqueness."""
    if not _is_strict_int(dataset.schema_version) or (
        dataset.schema_version != ANNOTATION_SCHEMA_VERSION
    ):
        raise ValueError(
            f"Unsupported schema_version {dataset.schema_version!r}; "
            f"expected {ANNOTATION_SCHEMA_VERSION}"
        )
    seen: set[str] = set()
    for frame_ann in dataset.frames:
        if frame_ann.frame in seen:
            raise ValueError(f"Duplicate frame annotation entry: {frame_ann.frame!r}")
        seen.add(frame_ann.frame)
        for idx, seal in enumerate(frame_ann.seals):
            validate_seal_annotation(
                seal,
                frame_ann.width,
                frame_ann.height,
                prefix=f"{frame_ann.frame}:seals[{idx}]",
            )


def save_annotations(dataset: AnnotationDataset, path: Path | str) -> None:
    """Validate and atomically serialize an `AnnotationDataset` to JSON."""
    validate_dataset(dataset)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dataset.to_dict(), handle, indent=2)
            handle.write("\n")
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def load_annotations(path: Path | str) -> AnnotationDataset:
    """Load and validate an `AnnotationDataset` from JSON."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Annotations file not found: {source}")
    raw = json.loads(source.read_text(encoding="utf-8"))
    return AnnotationDataset.from_dict(raw)


def rasterize_polygon_mask(polygon: Sequence[Point], width: int, height: int) -> np.ndarray:
    """Rasterize a single polygon into a boolean `(height, width)` mask."""
    if not _is_strict_int(width) or width <= 0:
        raise ValueError(f"width must be a positive integer, got {width!r}")
    if not _is_strict_int(height) or height <= 0:
        raise ValueError(f"height must be a positive integer, got {height!r}")
    if len(polygon) < 3:
        raise ValueError(f"Polygon must have at least 3 vertices, got {len(polygon)}")

    canvas = np.zeros((height, width), dtype=np.uint8)
    pts = np.asarray(polygon, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(canvas, [pts], color=1)
    return canvas.astype(np.bool_)


def rasterize_seals_mask(
    seals: Sequence[SealAnnotation],
    width: int,
    height: int,
) -> np.ndarray:
    """Rasterize all seal polygons in a frame into a boolean `(height, width)` union mask."""
    if not _is_strict_int(width) or width <= 0:
        raise ValueError(f"width must be a positive integer, got {width!r}")
    if not _is_strict_int(height) or height <= 0:
        raise ValueError(f"height must be a positive integer, got {height!r}")

    canvas = np.zeros((height, width), dtype=np.uint8)
    if seals:
        polys = [np.asarray(seal.polygon, dtype=np.int32).reshape((-1, 1, 2)) for seal in seals]
        cv2.fillPoly(canvas, polys, color=1)
    return canvas.astype(np.bool_)


def rasterize_frame_mask(frame: FrameAnnotation) -> np.ndarray:
    """Rasterize all seals in a `FrameAnnotation` into its native `(H, W)` boolean mask."""
    return rasterize_seals_mask(frame.seals, width=frame.width, height=frame.height)
