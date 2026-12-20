"""Annolid-style semi-transparent seal mask, contour, body-part dot, and legend renderer."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from seal_tracker.config import Point, RenderConfig, SealDetection


def _draw_keypoint_dot(
    canvas: np.ndarray,
    point: Point,
    color_bgr: tuple[int, int, int],
    config: RenderConfig,
) -> None:
    height, width = canvas.shape[:2]
    x, y = int(point[0]), int(point[1])
    if not (0 <= x < width and 0 <= y < height):
        return
    if config.dot_outline_thickness > 0:
        cv2.circle(
            canvas,
            (x, y),
            config.dot_radius + config.dot_outline_thickness,
            config.dot_outline_color_bgr,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
    cv2.circle(
        canvas,
        (x, y),
        config.dot_radius,
        color_bgr,
        thickness=-1,
        lineType=cv2.LINE_AA,
    )


def draw_legend(canvas: np.ndarray, config: RenderConfig) -> None:
    """Draw a compact, legible color legend box (`Seal`, `Head`, `Tail`, `Flipper`) in-place."""
    height, width = canvas.shape[:2]
    min_dim = min(height, width)

    # Scale typography and spacing smoothly from small thumbnails up to 1080p+.
    scale = float(np.clip(min_dim / 1400.0, 0.30, 0.60))
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1

    entries: list[tuple[str, tuple[int, int, int], str]] = [
        ("Seal", config.mask_color_bgr, "swatch"),
        ("Head", config.head_color_bgr, "dot"),
        ("Tail", config.tail_color_bgr, "dot"),
        ("Flipper", config.flipper_color_bgr, "dot"),
    ]

    text_sizes = [cv2.getTextSize(label, font, scale, thickness)[0] for label, _, _ in entries]
    max_text_w = max(w for w, _ in text_sizes)
    text_h = max(h for _, h in text_sizes)

    pad = max(4, int(round(min_dim * 0.012)))
    margin = max(4, int(round(min_dim * 0.015)))
    marker_r = max(3, min(config.dot_radius, int(round(text_h * 0.55))))
    marker_col_w = marker_r * 2 + max(4, pad)
    row_h = max(text_h + max(4, pad // 2), marker_r * 2 + 4)

    box_w = min(width - 2 * margin, pad * 2 + marker_col_w + max_text_w + 2)
    box_h = min(height - 2 * margin, pad * 2 + row_h * len(entries))
    if box_w <= 8 or box_h <= 8:
        return

    x0 = margin
    y0 = margin
    x1 = min(width - 1, x0 + box_w)
    y1 = min(height - 1, y0 + box_h)

    roi = canvas[y0:y1, x0:x1]
    bg = np.full_like(roi, (22, 22, 22), dtype=np.uint8)
    cv2.addWeighted(bg, 0.72, roi, 0.28, 0.0, dst=roi)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (190, 190, 190), thickness=1, lineType=cv2.LINE_AA)

    for idx, (label, color_bgr, kind) in enumerate(entries):
        cy = y0 + pad + idx * row_h + row_h // 2
        if cy + marker_r >= y1:
            break
        cx = x0 + pad + marker_r

        if kind == "swatch":
            sx0 = max(x0 + 1, cx - marker_r)
            sy0 = max(y0 + 1, cy - marker_r)
            sx1 = min(x1 - 1, cx + marker_r)
            sy1 = min(y1 - 1, cy + marker_r)
            swatch_roi = canvas[sy0:sy1 + 1, sx0:sx1 + 1]
            fill = np.full_like(swatch_roi, color_bgr, dtype=np.uint8)
            cv2.addWeighted(
                fill,
                config.mask_alpha,
                swatch_roi,
                1.0 - config.mask_alpha,
                0.0,
                dst=swatch_roi,
            )
            cv2.rectangle(
                canvas,
                (sx0, sy0),
                (sx1, sy1),
                color_bgr,
                thickness=1,
                lineType=cv2.LINE_AA,
            )
        else:
            if config.dot_outline_thickness > 0:
                cv2.circle(
                    canvas,
                    (cx, cy),
                    marker_r + 1,
                    config.dot_outline_color_bgr,
                    thickness=-1,
                    lineType=cv2.LINE_AA,
                )
            cv2.circle(
                canvas,
                (cx, cy),
                marker_r,
                color_bgr,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )

        text_x = x0 + pad + marker_col_w
        text_y = min(y1 - 2, cy + text_h // 2)
        cv2.putText(
            canvas,
            label,
            (text_x, text_y),
            font,
            scale,
            (245, 245, 245),
            thickness,
            cv2.LINE_AA,
        )


def render_frame(
    frame_bgr: np.ndarray,
    detections: Sequence[SealDetection],
    config: RenderConfig | None = None,
) -> np.ndarray:
    """Render semi-transparent single-color seal masks, crisp contours, RGB dots, and legend."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
        raise ValueError(
            "frame_bgr must be a 3-channel uint8 BGR image (H, W, 3), "
            f"got shape={frame_bgr.shape}, dtype={frame_bgr.dtype}"
        )

    cfg = config if config is not None else RenderConfig()
    height, width = frame_bgr.shape[:2]
    output = frame_bgr.copy()

    # Validate shapes and build a union mask so overlapping seals blend uniformly.
    union_mask = np.zeros((height, width), dtype=np.bool_)
    for idx, det in enumerate(detections):
        if det.mask.shape != (height, width):
            raise ValueError(
                f"detections[{idx}].mask shape {det.mask.shape} does not match "
                f"frame shape ({height}, {width})"
            )
        union_mask |= det.mask

    if union_mask.any():
        alpha = float(cfg.mask_alpha)
        color_arr = np.asarray(cfg.mask_color_bgr, dtype=np.float32)
        blended = output[union_mask].astype(np.float32) * (1.0 - alpha) + color_arr * alpha
        output[union_mask] = np.clip(np.round(blended), 0, 255).astype(np.uint8)

    # Draw crisp full-opacity contour outlines per seal.
    for det in detections:
        if not det.mask.any():
            continue
        contours, _ = cv2.findContours(
            det.mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if contours:
            cv2.drawContours(
                output,
                contours,
                contourIdx=-1,
                color=cfg.mask_color_bgr,
                thickness=cfg.contour_thickness,
                lineType=cv2.LINE_AA,
            )

    # Draw body-part dots ONLY on top of masks (strictly zero connecting/skeleton lines).
    for det in detections:
        if det.head is not None:
            _draw_keypoint_dot(output, det.head, cfg.head_color_bgr, cfg)
        if det.tail is not None:
            _draw_keypoint_dot(output, det.tail, cfg.tail_color_bgr, cfg)
        for flipper in det.flippers:
            _draw_keypoint_dot(output, flipper, cfg.flipper_color_bgr, cfg)

    if cfg.show_legend:
        draw_legend(output, cfg)

    return output
