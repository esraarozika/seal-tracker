"""Unit tests for Annolid-style semi-transparent mask, contour, dots, and legend rendering."""

from __future__ import annotations

import numpy as np
import pytest

from seal_tracker.config import (
    COLOR_FLIPPER_BGR,
    COLOR_HEAD_BGR,
    COLOR_MASK_BGR,
    COLOR_TAIL_BGR,
    MASK_ALPHA,
    RenderConfig,
    SealDetection,
)
from seal_tracker.render import render_frame


def test_render_frame_blends_mask_semi_transparently_with_crisp_contour_and_no_mutation() -> None:
    frame = np.full((240, 320, 3), 100, dtype=np.uint8)
    original = frame.copy()

    mask = np.zeros((240, 320), dtype=np.bool_)
    mask[80:160, 120:240] = True
    det = SealDetection(
        mask=mask,
        head=None,
        tail=None,
        flippers=(),
        confidence=0.95,
    )

    cfg = RenderConfig(show_legend=False)
    rendered = render_frame(frame, [det], cfg)

    # Does not mutate input frame and preserves shape/dtype
    assert np.array_equal(frame, original)
    assert rendered.shape == frame.shape
    assert rendered.dtype == np.uint8

    # Interior pixel is alpha-blended (background stays visible, neither raw bg nor opaque mask)
    expected_interior = np.round(
        np.array(COLOR_MASK_BGR) * MASK_ALPHA + np.array([100, 100, 100]) * (1.0 - MASK_ALPHA)
    ).astype(np.uint8)
    interior_px = rendered[120, 180]
    assert np.allclose(interior_px, expected_interior, atol=2)
    assert not np.array_equal(interior_px, np.array(COLOR_MASK_BGR, dtype=np.uint8))
    assert not np.array_equal(interior_px, np.array([100, 100, 100], dtype=np.uint8))

    # Contour border pixel is full-opacity mask color
    border_px = rendered[80, 180]
    assert np.array_equal(border_px, np.array(COLOR_MASK_BGR, dtype=np.uint8))

    # Outside mask pixel remains untouched when legend is disabled
    assert np.array_equal(rendered[10, 10], np.array([100, 100, 100], dtype=np.uint8))


def test_render_frame_draws_rgb_dots_only_without_connecting_lines() -> None:
    frame = np.full((240, 320, 3), 40, dtype=np.uint8)
    mask = np.zeros((240, 320), dtype=np.bool_)
    mask[70:170, 60:260] = True

    head = (90, 120)
    tail = (230, 120)
    flippers = ((150, 155), (165, 85))
    det = SealDetection(
        mask=mask,
        head=head,
        tail=tail,
        flippers=flippers,
        confidence=0.91,
    )

    cfg = RenderConfig(show_legend=False, dot_radius=5)
    rendered = render_frame(frame, [det], cfg)

    # Exact dot center colors match Red (head), Green (tail), Blue (flippers)
    assert tuple(int(c) for c in rendered[head[1], head[0]]) == COLOR_HEAD_BGR
    assert tuple(int(c) for c in rendered[tail[1], tail[0]]) == COLOR_TAIL_BGR
    for fx, fy in flippers:
        assert tuple(int(c) for c in rendered[fy, fx]) == COLOR_FLIPPER_BGR

    # Midpoint strictly between head and tail has ONLY the semi-transparent mask fill
    # (no skeleton/connecting line drawn between head and tail)
    mid_x, mid_y = 160, 120
    expected_mask_blend = np.round(
        np.array(COLOR_MASK_BGR) * MASK_ALPHA + np.array([40, 40, 40]) * (1.0 - MASK_ALPHA)
    ).astype(np.uint8)
    assert np.allclose(rendered[mid_y, mid_x], expected_mask_blend, atol=2)


def test_render_frame_handles_missing_parts_and_zero_detections_with_legend() -> None:
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    rendered_empty = render_frame(frame, [], RenderConfig(show_legend=True))

    assert rendered_empty.shape == frame.shape
    # Legend box should visibly modify the top-left corner even with 0 detections
    assert not np.array_equal(rendered_empty[:110, :180], frame[:110, :180])
    # Rest of frame stays unchanged
    assert np.array_equal(rendered_empty[200:, 300:], frame[200:, 300:])

    # Detection with occluded head and no flippers renders cleanly
    mask = np.zeros((360, 640), dtype=np.bool_)
    mask[180:260, 280:400] = True
    det = SealDetection(mask=mask, head=None, tail=(380, 220), flippers=(), confidence=0.8)
    rendered_partial = render_frame(frame, [det], RenderConfig(show_legend=True))
    assert tuple(int(c) for c in rendered_partial[220, 380]) == COLOR_TAIL_BGR


@pytest.mark.parametrize(
    ("height", "width"),
    [
        (120, 160),  # tiny landscape
        (640, 360),  # portrait (iPhone vertical)
        (1080, 1920),  # 1080p HD
    ],
)
def test_render_frame_scales_legend_cleanly_across_varied_resolutions(
    height: int,
    width: int,
) -> None:
    frame = np.full((height, width, 3), 90, dtype=np.uint8)
    rendered = render_frame(frame, [], RenderConfig(show_legend=True))

    assert rendered.shape == (height, width, 3)
    assert rendered.dtype == np.uint8
    assert not np.array_equal(rendered, frame)


def test_render_frame_rejects_mismatched_mask_shape() -> None:
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    bad_mask = np.zeros((50, 60), dtype=np.bool_)
    det = SealDetection(mask=bad_mask, head=None, tail=None, flippers=(), confidence=0.5)

    with pytest.raises(ValueError, match="shape"):
        render_frame(frame, [det], RenderConfig())


def test_render_legend_respects_zero_dot_outline_thickness() -> None:
    frame = np.full((360, 640, 3), 100, dtype=np.uint8)
    sentinel_outline = (0, 255, 255)
    cfg = RenderConfig(
        show_legend=True,
        dot_outline_thickness=0,
        dot_outline_color_bgr=sentinel_outline,
    )
    rendered = render_frame(frame, [], cfg)

    # With dot_outline_thickness=0, the legend must never paint the sentinel outline color
    matches = np.all(rendered == np.array(sentinel_outline, dtype=np.uint8), axis=-1)
    assert not matches.any()

