"""Unit tests for annotation schema, validation, persistence, and mask rasterization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from seal_tracker.annotate import (
    ANNOTATION_SCHEMA_VERSION,
    AnnotationDataset,
    FrameAnnotation,
    SealAnnotation,
    load_annotations,
    rasterize_seals_mask,
    save_annotations,
    validate_dataset,
)


def test_annotation_dataset_roundtrip_multi_seal_occluded_and_empty_frames(
    tmp_path: Path,
) -> None:
    dataset = AnnotationDataset(
        schema_version=ANNOTATION_SCHEMA_VERSION,
        frames=(
            FrameAnnotation(
                frame="0000_00272_gerade_f000000.png",
                width=640,
                height=360,
                seals=(
                    SealAnnotation(
                        polygon=((100, 100), (200, 100), (200, 180), (100, 180)),
                        head=(110, 140),
                        tail=(195, 140),
                        flippers=((145, 175), (155, 105)),
                    ),
                    SealAnnotation(
                        polygon=((300, 200), (380, 200), (360, 260)),
                        head=None,
                        tail=(370, 230),
                        flippers=(),
                    ),
                ),
            ),
            FrameAnnotation(
                frame="0001_DJI_0059_f000010.png",
                width=1280,
                height=720,
                seals=(),
            ),
        ),
    )

    out_path = tmp_path / "annotations" / "train_annotations.json"
    save_annotations(dataset, out_path)

    assert out_path.is_file()
    raw = json.loads(out_path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == ANNOTATION_SCHEMA_VERSION
    assert len(raw["frames"]) == 2
    assert raw["frames"][1]["seals"] == []

    loaded = load_annotations(out_path)
    assert loaded == dataset


def test_validator_rejects_short_polygon_out_of_bounds_negative_dims_and_duplicates() -> None:
    # Polygon with fewer than 3 vertices
    with pytest.raises(ValueError, match="at least 3"):
        SealAnnotation(polygon=((10, 10), (20, 20)))

    # Negative or zero dimensions
    with pytest.raises(ValueError, match="width"):
        FrameAnnotation(frame="a.png", width=0, height=100, seals=())
    with pytest.raises(ValueError, match="height"):
        FrameAnnotation(frame="a.png", width=100, height=-5, seals=())

    # Polygon vertex out of bounds
    with pytest.raises(ValueError, match="out of bounds"):
        FrameAnnotation(
            frame="a.png",
            width=100,
            height=100,
            seals=(SealAnnotation(polygon=((0, 0), (100, 0), (50, 50))),),
        )

    # Head keypoint out of bounds
    with pytest.raises(ValueError, match="out of bounds"):
        FrameAnnotation(
            frame="a.png",
            width=100,
            height=100,
            seals=(
                SealAnnotation(
                    polygon=((10, 10), (50, 10), (50, 50)),
                    head=(-1, 20),
                ),
            ),
        )

    # Flipper keypoint out of bounds
    with pytest.raises(ValueError, match="out of bounds"):
        FrameAnnotation(
            frame="a.png",
            width=100,
            height=100,
            seals=(
                SealAnnotation(
                    polygon=((10, 10), (50, 10), (50, 50)),
                    flippers=((20, 105),),
                ),
            ),
        )

    # Duplicate frame entries
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        AnnotationDataset(
            frames=(
                FrameAnnotation(frame="dup.png", width=100, height=100, seals=()),
                FrameAnnotation(frame="dup.png", width=100, height=100, seals=()),
            )
        )


def test_load_annotations_rejects_malformed_json_records(tmp_path: Path) -> None:
    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text(json.dumps({"schema_version": 99, "frames": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_annotations(bad_schema)

    bad_poly = tmp_path / "bad_poly.json"
    bad_poly.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "frames": [
                    {
                        "frame": "f.png",
                        "width": 100,
                        "height": 100,
                        "seals": [{"polygon": [[1, 1], [2, 2]]}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="at least 3"):
        load_annotations(bad_poly)


def test_rasterize_seals_mask_handles_empty_multiple_and_edge_touching_polygons() -> None:
    # Empty frame -> all False
    empty_mask = rasterize_seals_mask((), width=40, height=30)
    assert empty_mask.shape == (30, 40)
    assert empty_mask.dtype == np.bool_
    assert not empty_mask.any()

    # Two disjoint seals including one touching image edges (0 and width-1 / height-1)
    seal_a = SealAnnotation(polygon=((0, 0), (9, 0), (9, 9), (0, 9)))
    seal_b = SealAnnotation(polygon=((30, 20), (39, 20), (39, 29), (30, 29)))
    mask = rasterize_seals_mask((seal_a, seal_b), width=40, height=30)

    assert mask.shape == (30, 40)
    assert mask.dtype == np.bool_
    assert mask[0, 0]
    assert mask[5, 5]
    assert mask[29, 39]
    assert not mask[15, 15]
    assert int(mask.sum()) == 200  # Two 10x10 squares (inclusive bounds 0..9 and 30..39)


def test_validate_dataset_accepts_valid_dataset_with_zero_seals() -> None:
    ds = AnnotationDataset(
        frames=(FrameAnnotation(frame="empty.png", width=320, height=240, seals=()),)
    )
    validate_dataset(ds)
