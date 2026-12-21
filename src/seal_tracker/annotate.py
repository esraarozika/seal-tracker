"""Interactive polygon + keypoint annotation session, HUD renderer, and CLI handler."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from seal_tracker._annotate_schema import (
    ANNOTATION_SCHEMA_VERSION,
    AnnotationDataset,
    FrameAnnotation,
    SealAnnotation,
    load_annotations,
    rasterize_frame_mask,
    rasterize_polygon_mask,
    rasterize_seals_mask,
    save_annotations,
    validate_dataset,
    validate_seal_annotation,
)
from seal_tracker.config import (
    COLOR_FLIPPER_BGR,
    COLOR_HEAD_BGR,
    COLOR_MASK_BGR,
    COLOR_TAIL_BGR,
    MASK_ALPHA,
    Point,
)

__all__ = [
    "ANNOTATION_SCHEMA_VERSION",
    "AnnotationDataset",
    "AnnotationSession",
    "AnnotationStage",
    "FrameAnnotation",
    "SealAnnotation",
    "dispatch_key",
    "handle_annotate",
    "load_annotations",
    "rasterize_frame_mask",
    "rasterize_polygon_mask",
    "rasterize_seals_mask",
    "render_annotation_canvas",
    "run_annotation_ui",
    "save_annotations",
    "validate_dataset",
    "validate_seal_annotation",
]


class AnnotationStage(str, Enum):
    """Interactive per-seal labeling stage matching the Annolid polygon + dot workflow."""

    POLYGON = "polygon"
    HEAD = "head"
    TAIL = "tail"
    FLIPPERS = "flippers"


def _read_manifest_filenames(manifest_path: Path) -> list[str]:
    if not manifest_path.is_file():
        return []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, TypeError, OSError):
        return []
    if not isinstance(manifest, dict):
        return []
    raw_frames = manifest.get("frames")
    if not isinstance(raw_frames, list):
        return []
    return [
        item["filename"]
        for item in raw_frames
        if isinstance(item, dict) and isinstance(item.get("filename"), str)
    ]


def _discover_frame_paths(frames_dir: Path) -> list[Path]:
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Frames directory does not exist: {frames_dir}")

    pngs = {
        path.name: path
        for path in sorted(frames_dir.iterdir(), key=lambda p: p.name)
        if path.is_file() and not path.name.startswith(".") and path.suffix.lower() == ".png"
    }
    if not pngs:
        raise ValueError(f"No PNG frames found in directory: {frames_dir}")

    ordered: list[Path] = []
    for name in _read_manifest_filenames(frames_dir / "manifest.json"):
        if name in pngs:
            ordered.append(pngs.pop(name))
    ordered.extend(pngs[name] for name in sorted(pngs))
    return ordered


def _probe_image_size(path: Path) -> tuple[int, int]:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read frame image: {path}")
    height, width = int(img.shape[0]), int(img.shape[1])
    return width, height


class AnnotationSession:
    """Headless state machine managing polygon + keypoint labeling, resume, and atomic saving."""

    def __init__(
        self,
        frame_paths: Sequence[Path],
        output_path: Path | str,
        *,
        existing_dataset: AnnotationDataset | None = None,
    ) -> None:
        if not frame_paths:
            raise ValueError("AnnotationSession requires at least one frame")

        self.frame_paths: list[Path] = [Path(p) for p in frame_paths]
        self.output_path: Path = Path(output_path)
        self._frame_size_cache: dict[str, tuple[int, int]] = {}
        self._saved_frames: dict[str, FrameAnnotation] = {}

        if existing_dataset is not None:
            for frame_ann in existing_dataset.frames:
                self._saved_frames[frame_ann.frame] = frame_ann
                self._frame_size_cache[frame_ann.frame] = (frame_ann.width, frame_ann.height)

        # Resume at the first unannotated frame (or index 0 if all are complete).
        start_index = 0
        for idx, path in enumerate(self.frame_paths):
            if path.name not in self._saved_frames:
                start_index = idx
                break

        self.current_index: int = start_index
        self.stage: AnnotationStage = AnnotationStage.POLYGON
        self.current_seals: list[SealAnnotation] = []
        self.draft_polygon: list[Point] = []
        self.draft_head: Point | None = None
        self.draft_tail: Point | None = None
        self.draft_flippers: list[Point] = []
        self.status_message: str = (
            f"Resumed at frame {start_index + 1}/{len(self.frame_paths)}"
            if self._saved_frames
            else "Ready: click 3+ points around a seal to start"
        )
        self._load_current_frame_state()

    @classmethod
    def from_directory(
        cls,
        frames_dir: Path | str,
        output_path: Path | str,
    ) -> AnnotationSession:
        """Create a session from a frames directory, resuming if `output_path` already exists."""
        frame_paths = _discover_frame_paths(Path(frames_dir))
        out = Path(output_path)
        existing = load_annotations(out) if out.is_file() else None
        return cls(frame_paths=frame_paths, output_path=out, existing_dataset=existing)

    @property
    def total_frames(self) -> int:
        return len(self.frame_paths)

    @property
    def current_frame_path(self) -> Path:
        return self.frame_paths[self.current_index]

    @property
    def current_frame_name(self) -> str:
        return self.current_frame_path.name

    @property
    def saved_frame_count(self) -> int:
        return len(self._saved_frames)

    @property
    def is_current_frame_saved(self) -> bool:
        return self.current_frame_name in self._saved_frames

    @property
    def has_active_draft(self) -> bool:
        return (
            self.stage != AnnotationStage.POLYGON
            or bool(self.draft_polygon)
            or self.draft_head is not None
            or self.draft_tail is not None
            or bool(self.draft_flippers)
        )

    def current_frame_size(self) -> tuple[int, int]:
        name = self.current_frame_name
        if name not in self._frame_size_cache:
            self._frame_size_cache[name] = _probe_image_size(self.current_frame_path)
        return self._frame_size_cache[name]

    def _clear_draft(self) -> None:
        self.stage = AnnotationStage.POLYGON
        self.draft_polygon = []
        self.draft_head = None
        self.draft_tail = None
        self.draft_flippers = []

    def _load_current_frame_state(self) -> None:
        self._clear_draft()
        existing = self._saved_frames.get(self.current_frame_name)
        self.current_seals = list(existing.seals) if existing is not None else []

    def _clamp_point(self, point: Point) -> Point:
        width, height = self.current_frame_size()
        x = min(max(int(point[0]), 0), width - 1)
        y = min(max(int(point[1]), 0), height - 1)
        return (x, y)

    def _commit_current_frame_record(self, *, allow_empty: bool) -> None:
        if self.current_seals or allow_empty:
            width, height = self.current_frame_size()
            self._saved_frames[self.current_frame_name] = FrameAnnotation(
                frame=self.current_frame_name,
                width=width,
                height=height,
                seals=tuple(self.current_seals),
            )
        elif self.current_frame_name in self._saved_frames:
            del self._saved_frames[self.current_frame_name]

    def add_point(self, point: Point) -> None:
        """Handle a left-click at pixel `(x, y)` for the active labeling stage."""
        clamped = self._clamp_point(point)
        if self.stage == AnnotationStage.POLYGON:
            self.draft_polygon.append(clamped)
            count = len(self.draft_polygon)
            if count < 3:
                self.status_message = f"Polygon: {count} point(s) — add at least {3 - count} more"
            else:
                self.status_message = (
                    f"Polygon: {count} points — press Enter/Space/Right-Click to close"
                )
        elif self.stage == AnnotationStage.HEAD:
            self.draft_head = clamped
            self.stage = AnnotationStage.TAIL
            self.status_message = "Head set — click TAIL [Green] or press 's' to skip"
        elif self.stage == AnnotationStage.TAIL:
            self.draft_tail = clamped
            self.stage = AnnotationStage.FLIPPERS
            self.status_message = (
                "Tail set — click visible FLIPPERS [Blue], then Enter/Right-Click to commit seal"
            )
        elif self.stage == AnnotationStage.FLIPPERS:
            self.draft_flippers.append(clamped)
            self.status_message = (
                f"Flippers: {len(self.draft_flippers)} marked — click more or Enter to finish seal"
            )

    def advance_stage(self) -> bool:
        """Advance the current seal stage (close polygon, skip part, or commit seal)."""
        if self.stage == AnnotationStage.POLYGON:
            if len(self.draft_polygon) < 3:
                self.status_message = "Need at least 3 polygon vertices before closing"
                return False
            self.stage = AnnotationStage.HEAD
            self.status_message = "Polygon closed — click HEAD [Red] or press 's' to skip"
            return True

        if self.stage == AnnotationStage.HEAD:
            self.draft_head = None
            self.stage = AnnotationStage.TAIL
            self.status_message = "Head skipped — click TAIL [Green] or press 's' to skip"
            return True

        if self.stage == AnnotationStage.TAIL:
            self.draft_tail = None
            self.stage = AnnotationStage.FLIPPERS
            self.status_message = (
                "Tail skipped — click visible FLIPPERS [Blue] or Enter/Right-Click to commit seal"
            )
            return True

        # AnnotationStage.FLIPPERS -> commit seal
        seal = SealAnnotation(
            polygon=tuple(self.draft_polygon),
            head=self.draft_head,
            tail=self.draft_tail,
            flippers=tuple(self.draft_flippers),
        )
        self.current_seals.append(seal)
        self._clear_draft()
        self._commit_current_frame_record(allow_empty=False)
        self.save()
        self.status_message = (
            f"Saved seal #{len(self.current_seals)} — outline next seal or press 'n' for next frame"
        )
        return True

    def skip_part(self) -> bool:
        """Skip an occluded head/tail or finish flippers during keypoint placement."""
        if self.stage == AnnotationStage.POLYGON:
            self.status_message = "In POLYGON stage — press '0' to mark a 0-seal frame"
            return False
        return self.advance_stage()

    def undo(self) -> bool:
        """Undo the last click, step back a stage, or remove the last committed seal."""
        if self.stage == AnnotationStage.FLIPPERS:
            if self.draft_flippers:
                self.draft_flippers.pop()
                self.status_message = (
                    f"Removed last flipper ({len(self.draft_flippers)} remaining)"
                )
                return True
            self.draft_tail = None
            self.stage = AnnotationStage.TAIL
            self.status_message = "Returned to TAIL stage"
            return True

        if self.stage == AnnotationStage.TAIL:
            self.draft_head = None
            self.stage = AnnotationStage.HEAD
            self.status_message = "Returned to HEAD stage"
            return True

        if self.stage == AnnotationStage.HEAD:
            self.stage = AnnotationStage.POLYGON
            self.status_message = "Reopened POLYGON — add/undo points or Enter to close"
            return True

        # AnnotationStage.POLYGON
        if self.draft_polygon:
            self.draft_polygon.pop()
            self.status_message = f"Removed last vertex ({len(self.draft_polygon)} remaining)"
            return True

        if self.current_seals:
            self.current_seals.pop()
            self._commit_current_frame_record(allow_empty=False)
            self.save()
            self.status_message = (
                f"Removed last committed seal ({len(self.current_seals)} left on frame)"
            )
            return True

        self.status_message = "Nothing to undo on this frame"
        return False

    def cancel_draft(self) -> None:
        """Discard only the in-progress seal draft without altering committed seals."""
        self._clear_draft()
        self.status_message = "Cancelled active seal draft"

    def mark_empty_frame(self, *, auto_advance: bool = True) -> None:
        """Explicitly record the current frame as having 0 seals (hard-negative example)."""
        self._clear_draft()
        self.current_seals = []
        self._commit_current_frame_record(allow_empty=True)
        self.save()
        if auto_advance and self.current_index + 1 < self.total_frames:
            self.current_index += 1
            self._load_current_frame_state()
            self.status_message = "Saved previous frame as 0-seal background"
        else:
            self.status_message = "Saved frame as 0-seal background"

    def _navigate(self, delta: int) -> bool:
        if self.has_active_draft:
            self.status_message = "Finish or cancel ('c') the active seal before changing frames"
            return False
        target = self.current_index + delta
        if not (0 <= target < self.total_frames):
            boundary = "first" if delta < 0 else "last"
            self.status_message = f"Already at the {boundary} frame"
            return False

        if self.current_seals or self.is_current_frame_saved:
            self._commit_current_frame_record(allow_empty=self.is_current_frame_saved)
            self.save()

        self.current_index = target
        self._load_current_frame_state()
        self.status_message = f"Moved to frame {self.current_index + 1}/{self.total_frames}"
        return True

    def next_frame(self) -> bool:
        """Save current frame if annotated and move to the next frame."""
        return self._navigate(1)

    def prev_frame(self) -> bool:
        """Save current frame if annotated and move to the previous frame."""
        return self._navigate(-1)

    def get_dataset(self) -> AnnotationDataset:
        """Build a validated `AnnotationDataset` ordered consistently with the frame directory."""
        ordered_frames: list[FrameAnnotation] = []
        included: set[str] = set()
        for path in self.frame_paths:
            if path.name in self._saved_frames:
                ordered_frames.append(self._saved_frames[path.name])
                included.add(path.name)
        for name in sorted(self._saved_frames):
            if name not in included:
                ordered_frames.append(self._saved_frames[name])
        return AnnotationDataset(
            schema_version=ANNOTATION_SCHEMA_VERSION,
            frames=tuple(ordered_frames),
        )

    def save(self) -> None:
        """Atomically persist all annotated frames to `output_path`."""
        if self.current_seals:
            self._commit_current_frame_record(allow_empty=False)
        save_annotations(self.get_dataset(), self.output_path)


_STAGE_PROMPTS: dict[AnnotationStage, tuple[str, tuple[int, int, int]]] = {
    AnnotationStage.POLYGON: (
        "STEP: Outline POLYGON (3+ left-clicks, Enter/Space/Right-Click to close)",
        (0, 255, 255),
    ),
    AnnotationStage.HEAD: (
        "STEP: Click HEAD [Red] (or 's'/Right-Click to skip if occluded)",
        (80, 120, 255),
    ),
    AnnotationStage.TAIL: (
        "STEP: Click TAIL [Green] (or 's'/Right-Click to skip if occluded)",
        (80, 255, 120),
    ),
    AnnotationStage.FLIPPERS: (
        "STEP: Click visible FLIPPERS [Blue] (Enter/Space/Right-Click to commit seal)",
        (255, 170, 80),
    ),
}
_HUD_KEYS_HINT: str = (
    "L-Click:Add  Enter/Space/R-Click:Advance  s:Skip  u:Undo  "
    "c:Cancel  0:No-Seal  n/p:Next/Prev  w:Save  q:Quit"
)


def _draw_dot(
    canvas: np.ndarray,
    point: Point,
    color_bgr: tuple[int, int, int],
    radius: int = 5,
) -> None:
    cv2.circle(canvas, point, radius + 1, (255, 255, 255), thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, point, radius, color_bgr, thickness=-1, lineType=cv2.LINE_AA)


def _draw_seal_keypoints(
    canvas: np.ndarray,
    head: Point | None,
    tail: Point | None,
    flippers: Sequence[Point],
) -> None:
    if head is not None:
        _draw_dot(canvas, head, COLOR_HEAD_BGR)
    if tail is not None:
        _draw_dot(canvas, tail, COLOR_TAIL_BGR)
    for flipper in flippers:
        _draw_dot(canvas, flipper, COLOR_FLIPPER_BGR)


def _blend_hud_strip(canvas: np.ndarray, y0: int, y1: int) -> None:
    roi = canvas[y0:y1, :]
    bg = np.full_like(roi, (20, 20, 20), dtype=np.uint8)
    cv2.addWeighted(bg, 0.72, roi, 0.28, 0.0, dst=roi)


def _draw_committed_seals(canvas: np.ndarray, seals: Sequence[SealAnnotation]) -> None:
    if not seals:
        return
    height, width = canvas.shape[:2]
    union_mask = rasterize_seals_mask(seals, width=width, height=height)
    overlay = canvas.copy()
    overlay[union_mask] = COLOR_MASK_BGR
    cv2.addWeighted(overlay, MASK_ALPHA, canvas, 1.0 - MASK_ALPHA, 0.0, dst=canvas)

    for seal in seals:
        poly = np.asarray(seal.polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(
            canvas,
            [poly],
            isClosed=True,
            color=COLOR_MASK_BGR,
            thickness=2,
            lineType=cv2.LINE_AA,
        )
        _draw_seal_keypoints(canvas, seal.head, seal.tail, seal.flippers)


def _draw_active_draft(
    canvas: np.ndarray,
    session: AnnotationSession,
    cursor: Point | None,
) -> None:
    draft_color = (0, 255, 255)  # Bright yellow for active draft
    if session.draft_polygon:
        height, width = canvas.shape[:2]
        pts = np.asarray(session.draft_polygon, dtype=np.int32).reshape((-1, 1, 2))
        is_closed = session.stage != AnnotationStage.POLYGON
        if is_closed and len(session.draft_polygon) >= 3:
            draft_mask = rasterize_polygon_mask(session.draft_polygon, width=width, height=height)
            draft_overlay = canvas.copy()
            draft_overlay[draft_mask] = draft_color
            cv2.addWeighted(draft_overlay, 0.22, canvas, 0.78, 0.0, dst=canvas)
        if len(session.draft_polygon) >= 2:
            cv2.polylines(
                canvas,
                [pts],
                isClosed=is_closed,
                color=draft_color,
                thickness=2,
                lineType=cv2.LINE_AA,
            )
        if not is_closed and cursor is not None:
            cv2.line(
                canvas,
                session.draft_polygon[-1],
                cursor,
                (180, 255, 255),
                thickness=1,
                lineType=cv2.LINE_AA,
            )
        for pt in session.draft_polygon:
            cv2.circle(canvas, pt, 4, draft_color, thickness=-1, lineType=cv2.LINE_AA)

    _draw_seal_keypoints(canvas, session.draft_head, session.draft_tail, session.draft_flippers)


def _draw_hud_bars(canvas: np.ndarray, session: AnnotationSession) -> None:
    height, width = canvas.shape[:2]
    prompt_text, prompt_color = _STAGE_PROMPTS[session.stage]
    saved_tag = "SAVED" if session.is_current_frame_saved else "UNSAVED"
    header_line = (
        f"Frame {session.current_index + 1}/{session.total_frames} "
        f"({session.saved_frame_count} saved) [{saved_tag}] | "
        f"{session.current_frame_name} | Seals: {len(session.current_seals)}"
    )

    hud_height = min(68, max(44, height // 8))
    _blend_hud_strip(canvas, 0, hud_height)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.42, min(0.58, width / 2200.0))
    cv2.putText(canvas, header_line, (10, 20), font, scale, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, prompt_text, (10, 42), font, scale, prompt_color, 1, cv2.LINE_AA)
    if hud_height >= 60:
        cv2.putText(
            canvas,
            session.status_message,
            (10, 62),
            font,
            scale * 0.9,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    footer_height = min(26, max(20, height // 24))
    _blend_hud_strip(canvas, height - footer_height, height)
    cv2.putText(
        canvas,
        _HUD_KEYS_HINT,
        (10, height - 7),
        font,
        max(0.36, scale * 0.82),
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )


def render_annotation_canvas(
    frame_bgr: np.ndarray,
    session: AnnotationSession,
    *,
    cursor: Point | None = None,
) -> np.ndarray:
    """Render live polygon mask preview, part dots, progress HUD, and keybinding hints."""
    canvas = frame_bgr.copy()
    _draw_committed_seals(canvas, session.current_seals)
    _draw_active_draft(canvas, session, cursor)
    _draw_hud_bars(canvas, session)
    return canvas


_NEXT_FRAME_EXT_KEYS: frozenset[int] = frozenset({63235, 2555904, 65363})
_PREV_FRAME_EXT_KEYS: frozenset[int] = frozenset({63234, 2424832, 65361})
_X11_CONTROL_KEYSYM_TO_ASCII: dict[int, int] = {
    0xFF08: 8,   # XK_BackSpace
    0xFF0D: 13,  # XK_Return
    0xFF1B: 27,  # XK_Escape
    0xFF8D: 13,  # XK_KP_Enter
}


def dispatch_key(session: AnnotationSession, key_raw: int) -> bool:
    """Apply an OpenCV `waitKeyEx` keycode to `session`; returns `False` when quitting."""
    if key_raw < 0:
        return True
    # Check both full codes (24-bit Windows arrows) and 16-bit keysyms (stripping X11 lock bits).
    key_sym = key_raw & 0xFFFF
    if key_raw in _NEXT_FRAME_EXT_KEYS or key_sym in _NEXT_FRAME_EXT_KEYS:
        session.next_frame()
        return True
    if key_raw in _PREV_FRAME_EXT_KEYS or key_sym in _PREV_FRAME_EXT_KEYS:
        session.prev_frame()
        return True
    key_sym = _X11_CONTROL_KEYSYM_TO_ASCII.get(key_sym, key_sym)
    if not (0 <= key_sym <= 0xFF):
        return True

    if key_sym in (ord("q"), ord("Q"), 27):  # q or Esc
        session.save()
        return False
    if key_sym in (13, 10, 32):  # Enter or Space
        session.advance_stage()
    elif key_sym in (ord("s"), ord("S")):
        session.skip_part()
    elif key_sym in (ord("u"), ord("U"), ord("z"), ord("Z"), 8, 127):
        session.undo()
    elif key_sym in (ord("c"), ord("C")):
        session.cancel_draft()
    elif key_sym in (ord("0"), ord("e"), ord("E")):
        session.mark_empty_frame(auto_advance=True)
    elif key_sym in (ord("n"), ord("N"), ord("]")):
        session.next_frame()
    elif key_sym in (ord("p"), ord("P"), ord("[")):
        session.prev_frame()
    elif key_sym in (ord("w"), ord("W")):
        session.save()
        session.status_message = f"Saved {session.saved_frame_count} frame(s)"
    return True


def run_annotation_ui(frames_dir: Path | str, output_path: Path | str) -> AnnotationDataset:
    """Launch the interactive OpenCV polygon-mask and keypoint annotation window."""
    session = AnnotationSession.from_directory(frames_dir=frames_dir, output_path=output_path)
    window_name = "Seal Tracker Annotator"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    init_w, init_h = session.current_frame_size()
    scale = min(1.0, 1280.0 / max(init_w, 1), 800.0 / max(init_h, 1))
    cv2.resizeWindow(window_name, max(320, int(init_w * scale)), max(240, int(init_h * scale)))

    state: dict[str, Any] = {
        "cursor": None,
        "loaded_index": -1,
        "image": None,
    }

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_MOUSEMOVE:
            state["cursor"] = (x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            session.add_point((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            session.advance_stage()

    cv2.setMouseCallback(window_name, _on_mouse)

    try:
        while True:
            if state["loaded_index"] != session.current_index or state["image"] is None:
                img = cv2.imread(str(session.current_frame_path), cv2.IMREAD_COLOR)
                if img is None:
                    raise RuntimeError(f"Failed to load frame: {session.current_frame_path}")
                state["image"] = img
                state["loaded_index"] = session.current_index

            canvas = render_annotation_canvas(
                state["image"],
                session,
                cursor=state["cursor"],
            )
            cv2.imshow(window_name, canvas)

            key_raw = cv2.waitKeyEx(30)
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                session.save()
                break

            if not dispatch_key(session, key_raw):
                break
    finally:
        cv2.destroyAllWindows()

    return session.get_dataset()


def handle_annotate(args: argparse.Namespace) -> int:
    """CLI handler for `seal_tracker.cli annotate`."""
    try:
        dataset = run_annotation_ui(frames_dir=args.frames_dir, output_path=args.out)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Saved {len(dataset.frames)} annotated frame(s) to {args.out}")
    return 0

