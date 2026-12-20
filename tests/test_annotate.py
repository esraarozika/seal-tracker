"""Unit tests for annotation schema, validation, persistence, and mask rasterization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from seal_tracker.annotate import (
    ANNOTATION_SCHEMA_VERSION,
    AnnotationDataset,
    AnnotationSession,
    AnnotationStage,
    FrameAnnotation,
    SealAnnotation,
    load_annotations,
    rasterize_seals_mask,
    render_annotation_canvas,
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


def _write_dummy_frames(frames_dir: Path, specs: list[tuple[str, int, int]]) -> None:
    import cv2

    frames_dir.mkdir(parents=True, exist_ok=True)
    for name, width, height in specs:
        img = np.full((height, width, 3), 80, dtype=np.uint8)
        assert cv2.imwrite(str(frames_dir / name), img)


def test_annotation_session_state_transitions_undo_skip_and_commit(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    _write_dummy_frames(
        frames_dir,
        [("0000_a.png", 320, 240), ("0001_b.png", 400, 300)],
    )
    out_json = tmp_path / "annotations" / "train_annotations.json"

    session = AnnotationSession.from_directory(frames_dir, out_json)
    assert session.current_index == 0
    assert session.stage == AnnotationStage.POLYGON
    assert session.saved_frame_count == 0

    # Fewer than 3 vertices cannot close polygon
    session.add_point((20, 20))
    session.add_point((80, 20))
    assert not session.advance_stage()
    assert session.stage == AnnotationStage.POLYGON

    # Undo removes last vertex, then add two more to reach 3 vertices
    session.undo()
    assert len(session.draft_polygon) == 1
    session.add_point((80, 20))
    session.add_point((80, 80))
    session.add_point((20, 80))
    assert session.advance_stage()
    assert session.stage == AnnotationStage.HEAD

    # Click head -> auto advances to TAIL
    session.add_point((30, 50))
    assert session.draft_head == (30, 50)
    assert session.stage == AnnotationStage.TAIL

    # Undo from TAIL clears head and returns to HEAD
    session.undo()
    assert session.draft_head is None
    assert session.stage == AnnotationStage.HEAD

    # Re-click head, skip occluded tail, add two flippers, undo one, commit seal
    session.add_point((32, 50))
    assert session.stage == AnnotationStage.TAIL
    assert session.skip_part()
    assert session.draft_tail is None
    assert session.stage == AnnotationStage.FLIPPERS

    session.add_point((50, 75))
    session.add_point((60, 75))
    session.undo()
    assert session.draft_flippers == [(50, 75)]

    assert session.advance_stage()
    assert session.stage == AnnotationStage.POLYGON
    assert len(session.current_seals) == 1
    committed = session.current_seals[0]
    assert committed.head == (32, 50)
    assert committed.tail is None
    assert committed.flippers == ((50, 75),)

    # Auto-saved on commit
    loaded = load_annotations(out_json)
    assert len(loaded.frames) == 1
    assert loaded.frames[0].frame == "0000_a.png"
    assert len(loaded.frames[0].seals) == 1


def test_annotation_session_empty_frame_navigation_and_resume(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    _write_dummy_frames(
        frames_dir,
        [
            ("0000_a.png", 320, 240),
            ("0001_b.png", 320, 240),
            ("0002_c.png", 200, 300),
        ],
    )
    out_json = tmp_path / "train_annotations.json"

    session = AnnotationSession.from_directory(frames_dir, out_json)
    # Mark frame 0 as 0-seal hard negative -> auto-saves and advances to frame 1
    session.mark_empty_frame(auto_advance=True)
    assert session.current_index == 1
    assert session.saved_frame_count == 1

    # Annotate 1 seal on frame 1
    for pt in ((10, 10), (90, 10), (90, 90)):
        session.add_point(pt)
    session.advance_stage()  # -> HEAD
    session.add_point((20, 20))  # -> TAIL
    session.add_point((85, 85))  # -> FLIPPERS
    session.advance_stage()  # -> commit seal
    assert session.saved_frame_count == 2

    # Navigating previous and next preserves committed data
    assert session.prev_frame()
    assert session.current_index == 0
    assert session.current_seals == []
    assert session.next_frame()
    assert session.current_index == 1
    assert len(session.current_seals) == 1
    session.save()

    # Re-opening resumes cleanly at frame 2 (first unannotated frame) without clobbering 0 and 1
    resumed = AnnotationSession.from_directory(frames_dir, out_json)
    assert resumed.current_index == 2
    assert resumed.current_frame_name == "0002_c.png"
    assert resumed.saved_frame_count == 2
    assert len(resumed.get_dataset().frames) == 2
    assert resumed.get_dataset().frames[0].seals == ()
    assert len(resumed.get_dataset().frames[1].seals) == 1


def test_annotation_session_blocks_navigation_with_active_draft_until_cancelled(
    tmp_path: Path,
) -> None:
    frames_dir = tmp_path / "frames"
    _write_dummy_frames(frames_dir, [("0000_a.png", 100, 100), ("0001_b.png", 100, 100)])
    out_json = tmp_path / "out.json"

    session = AnnotationSession.from_directory(frames_dir, out_json)
    session.add_point((10, 10))
    assert not session.next_frame()
    assert session.current_index == 0

    session.cancel_draft()
    assert session.next_frame()
    assert session.current_index == 1


def test_render_annotation_canvas_draws_preview_without_mutating_source(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    _write_dummy_frames(frames_dir, [("0000_a.png", 320, 240)])
    out_json = tmp_path / "out.json"

    session = AnnotationSession.from_directory(frames_dir, out_json)
    for pt in ((30, 30), (120, 30), (120, 120), (30, 120)):
        session.add_point(pt)
    session.advance_stage()
    session.add_point((45, 50))
    session.add_point((110, 110))
    session.add_point((75, 115))
    session.advance_stage()

    # Also start a second draft polygon
    session.add_point((180, 60))
    session.add_point((240, 60))

    raw = np.full((240, 320, 3), 50, dtype=np.uint8)
    raw_copy = raw.copy()
    canvas = render_annotation_canvas(raw, session)

    assert canvas.shape == raw.shape
    assert canvas.dtype == np.uint8
    assert np.array_equal(raw, raw_copy)
    assert not np.array_equal(canvas, raw)


def test_cli_annotate_handles_missing_dir_and_delegates_to_ui(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from seal_tracker import annotate as annotate_mod
    from seal_tracker.cli import main

    missing_code = main(
        [
            "annotate",
            "--frames-dir",
            str(tmp_path / "does-not-exist"),
            "--out",
            str(tmp_path / "out.json"),
        ]
    )
    assert missing_code == 1
    assert "does not exist" in capsys.readouterr().err

    called: dict[str, Path] = {}

    def _fake_ui(frames_dir: Path | str, output_path: Path | str) -> AnnotationDataset:
        called["frames_dir"] = Path(frames_dir)
        called["output_path"] = Path(output_path)
        return AnnotationDataset(
            frames=(FrameAnnotation(frame="0000_a.png", width=64, height=64, seals=()),)
        )

    monkeypatch.setattr(annotate_mod, "run_annotation_ui", _fake_ui)
    ok_code = main(
        [
            "annotate",
            "--frames-dir",
            str(tmp_path / "frames"),
            "--out",
            str(tmp_path / "train_annotations.json"),
        ]
    )
    assert ok_code == 0
    assert called["frames_dir"] == tmp_path / "frames"
    assert called["output_path"] == tmp_path / "train_annotations.json"


@pytest.mark.parametrize(
    "bad_frame_name",
    [
        "../escape.png",
        "../../etc/passwd",
        "/abs/path/frame.png",
        "subdir/frame.png",
        r"subdir\frame.png",
        ".",
        "..",
    ],
)
def test_frame_annotation_rejects_path_traversal_and_separators(bad_frame_name: str) -> None:
    with pytest.raises(ValueError, match="filename|separator|traversal|bare"):
        FrameAnnotation(frame=bad_frame_name, width=100, height=100, seals=())


def test_dispatch_key_handles_x11_arrow_keys_without_triggering_quit_or_skip(
    tmp_path: Path,
) -> None:
    from seal_tracker.annotate import dispatch_key

    frames_dir = tmp_path / "frames"
    _write_dummy_frames(
        frames_dir,
        [("0000_a.png", 200, 150), ("0001_b.png", 200, 150)],
    )
    out_json = tmp_path / "annotations.json"
    session = AnnotationSession.from_directory(frames_dir, out_json)

    # X11 Right Arrow (65363 = 0xFF53, low byte == ord('S')) must advance frame, not skip
    assert dispatch_key(session, 65363) is True
    assert session.current_index == 1

    # X11 Left Arrow (65361 = 0xFF51, low byte == ord('Q')) must move to prev frame, NOT quit
    assert dispatch_key(session, 65361) is True
    assert session.current_index == 0

    # macOS & Windows arrow codes also navigate cleanly
    assert dispatch_key(session, 63235) is True
    assert session.current_index == 1
    assert dispatch_key(session, 63234) is True
    assert session.current_index == 0
    assert dispatch_key(session, 2555904) is True
    assert session.current_index == 1
    assert dispatch_key(session, 2424832) is True
    assert session.current_index == 0

    # Unknown extended key whose low byte is 'q' must NOT quit
    assert dispatch_key(session, 0xFF00 | ord("q")) is True

    # Real ASCII 's' skips head in HEAD stage; real ASCII 'q' saves and signals exit
    for pt in ((10, 10), (50, 10), (50, 50)):
        session.add_point(pt)
    assert dispatch_key(session, 13) is True  # Enter -> HEAD
    assert session.stage == AnnotationStage.HEAD
    assert dispatch_key(session, ord("s")) is True  # Skip head -> TAIL
    assert session.stage == AnnotationStage.TAIL
    assert dispatch_key(session, ord("q")) is False
    assert out_json.is_file()


def test_annotation_session_undo_steps_back_all_stages_and_removes_committed_seal(
    tmp_path: Path,
) -> None:
    frames_dir = tmp_path / "frames"
    _write_dummy_frames(frames_dir, [("0000_a.png", 200, 150)])
    out_json = tmp_path / "annotations.json"
    session = AnnotationSession.from_directory(frames_dir, out_json)

    for pt in ((10, 10), (60, 10), (60, 60)):
        session.add_point(pt)
    session.advance_stage()  # -> HEAD
    assert session.undo()  # HEAD -> POLYGON
    assert session.stage == AnnotationStage.POLYGON
    assert len(session.draft_polygon) == 3

    session.advance_stage()  # -> HEAD
    session.add_point((20, 20))  # -> TAIL
    session.add_point((55, 55))  # -> FLIPPERS
    assert session.undo()  # FLIPPERS (empty) -> TAIL
    assert session.stage == AnnotationStage.TAIL
    assert session.draft_tail is None

    session.skip_part()  # -> FLIPPERS
    session.advance_stage()  # -> commit seal #1
    assert len(session.current_seals) == 1
    assert session.is_current_frame_saved

    # Undo committed seal removes it and un-saves frame cleanly
    assert session.undo()
    assert session.current_seals == []
    assert not session.is_current_frame_saved
    assert load_annotations(out_json).frames == ()


def test_annotation_session_respects_manifest_order_and_appends_unlisted_frames(
    tmp_path: Path,
) -> None:
    frames_dir = tmp_path / "frames"
    _write_dummy_frames(
        frames_dir,
        [
            ("a.png", 100, 80),
            ("b.png", 100, 80),
            ("c.png", 100, 80),
            ("d.png", 100, 80),
        ],
    )
    (frames_dir / "manifest.json").write_text(
        json.dumps({"frames": [{"filename": "c.png"}, {"filename": "a.png"}]}),
        encoding="utf-8",
    )

    session = AnnotationSession.from_directory(frames_dir, tmp_path / "out.json")
    assert [p.name for p in session.frame_paths] == ["c.png", "a.png", "b.png", "d.png"]


@pytest.mark.parametrize(
    "bad_manifest_json",
    [
        "[]",
        '{"frames": "not-a-list"}',
        '{"frames": [123, null, {"filename": "b.png"}]}',
    ],
)
def test_annotation_session_ignores_malformed_manifest_json_shapes(
    tmp_path: Path,
    bad_manifest_json: str,
) -> None:
    frames_dir = tmp_path / "frames"
    _write_dummy_frames(frames_dir, [("a.png", 100, 80), ("b.png", 100, 80)])
    (frames_dir / "manifest.json").write_text(bad_manifest_json, encoding="utf-8")

    session = AnnotationSession.from_directory(frames_dir, tmp_path / "out.json")
    assert sorted(p.name for p in session.frame_paths) == ["a.png", "b.png"]


def test_dispatch_key_tolerates_x11_lock_modifier_bits_while_blocking_extended_keys(
    tmp_path: Path,
) -> None:
    from seal_tracker.annotate import dispatch_key

    frames_dir = tmp_path / "frames"
    _write_dummy_frames(frames_dir, [("0000_a.png", 160, 120), ("0001_b.png", 160, 120)])
    out_json = tmp_path / "annotations.json"
    session = AnnotationSession.from_directory(frames_dir, out_json)

    # X11 NumLock/CapsLock modifier bits (0x100000) combined with arrow & ASCII keys
    assert dispatch_key(session, 0x100000 | 65363) is True
    assert session.current_index == 1
    assert dispatch_key(session, 0x100000 | 65361) is True
    assert session.current_index == 0
    assert dispatch_key(session, 0x100000 | ord("n")) is True
    assert session.current_index == 1

    # Unknown X11 extended keysym with modifier bits must still be ignored
    assert dispatch_key(session, 0x100000 | 0xFF00 | ord("q")) is True

    # ASCII 'q' with X11 Lock modifier still saves and quits
    assert dispatch_key(session, 0x100000 | ord("q")) is False
    assert out_json.is_file()


@pytest.mark.parametrize("modifier_mask", [0, 0x100000])
def test_dispatch_key_handles_x11_return_backspace_and_escape_keysyms(
    tmp_path: Path,
    modifier_mask: int,
) -> None:
    from seal_tracker.annotate import dispatch_key

    frames_dir = tmp_path / "frames"
    _write_dummy_frames(frames_dir, [("0000_a.png", 200, 150)])
    out_json = tmp_path / "annotations.json"
    session = AnnotationSession.from_directory(frames_dir, out_json)

    for pt in ((10, 10), (60, 10), (60, 60)):
        session.add_point(pt)

    # X11 XK_Return (0xFF0D = 65293) closes polygon -> HEAD
    assert dispatch_key(session, modifier_mask | 0xFF0D) is True
    assert session.stage == AnnotationStage.HEAD

    # X11 XK_BackSpace (0xFF08 = 65288) undoes HEAD -> POLYGON
    assert dispatch_key(session, modifier_mask | 0xFF08) is True
    assert session.stage == AnnotationStage.POLYGON

    # X11 XK_KP_Enter (0xFF8D = 65421) also advances polygon -> HEAD
    assert dispatch_key(session, modifier_mask | 0xFF8D) is True
    assert session.stage == AnnotationStage.HEAD

    # X11 XK_Escape (0xFF1B = 65307) saves and quits
    assert dispatch_key(session, modifier_mask | 0xFF1B) is False
    assert out_json.is_file()



