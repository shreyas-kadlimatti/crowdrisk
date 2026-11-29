"""OpenCV frame annotation for CrowdRisk AI display output."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

# BGR colors for OpenCV drawing
COLOR_NORMAL = (95, 215, 70)       # Green
COLOR_RISK = (55, 55, 245)         # Red
COLOR_INIT = (40, 185, 255)        # Amber
COLOR_TEXT_LIGHT = (245, 248, 252)
COLOR_BG_DARK = (16, 20, 28)
COLOR_BG_RISK = (22, 22, 165)


def _draw_filled_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    alpha: float = 0.78,
) -> None:
    x1, y1 = max(0, pt1[0]), max(0, pt1[1])
    x2, y2 = min(img.shape[1], pt2[0]), min(img.shape[0], pt2[1])
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.empty_like(roi)
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def annotate_frame_canvas(
    frame_bgr: np.ndarray,
    crowd_count: float,
    status: str,
    risk_score: Optional[float],
    processing_fps: float,
    buffer_len: int,
    window_size: int = 16,
    raw_status: Optional[str] = None,
) -> np.ndarray:
    """Annotate a copy of frame_bgr and return the BGR display canvas."""
    h, w = frame_bgr.shape[:2]
    min_display_h = 480
    max_display_w = 720
    if h < min_display_h:
        scale = min_display_h / float(h)
        disp_w = max(1, int(round(w * scale)))
        disp_h = min_display_h
        canvas = cv2.resize(frame_bgr, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
    elif w > max_display_w:
        scale = max_display_w / float(w)
        disp_w = max_display_w
        disp_h = max(1, int(round(h * scale)))
        canvas = cv2.resize(frame_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    else:
        canvas = frame_bgr.copy()
        disp_h, disp_w = canvas.shape[:2]

    if status == "RISK":
        accent = COLOR_RISK
    elif status == "NORMAL":
        accent = COLOR_NORMAL
    else:
        # INITIALIZING or MONITORING
        accent = COLOR_INIT

    # Scale typography proportionally to frame height
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale_ref = disp_h / 540.0
    title_scale = max(0.50, min(1.05, 0.62 * scale_ref))
    body_scale = max(0.45, min(0.90, 0.54 * scale_ref))
    warn_scale = max(0.48, min(0.95, 0.58 * scale_ref))
    thickness = max(1, int(round(1.6 * scale_ref)))
    title_thickness = max(2, int(round(2.0 * scale_ref)))
    border_thickness = max(4, int(round(min(disp_h, disp_w) * 0.014)))

    # Build HUD text lines
    if status == "INITIALIZING":
        lines = [
            ("CROWDRISK AI", title_scale, title_thickness, COLOR_TEXT_LIGHT),
            (f"Crowd Count: {int(round(crowd_count))}", body_scale, thickness, COLOR_TEXT_LIGHT),
            (f"Status: INITIALIZING ({buffer_len}/{window_size})", body_scale, title_thickness, accent),
            (f"Processing FPS: {processing_fps:.1f}", body_scale, thickness, COLOR_TEXT_LIGHT),
        ]
    else:
        score_pct = (risk_score or 0.0) * 100.0
        status_line = (
            f"Alert: {status} (Raw: {raw_status})"
            if raw_status and raw_status != status
            else f"Status: {status}"
        )
        lines = [
            ("CROWDRISK AI", title_scale, title_thickness, COLOR_TEXT_LIGHT),
            (f"Crowd Count: {int(round(crowd_count))}", body_scale, thickness, COLOR_TEXT_LIGHT),
            (status_line, body_scale, title_thickness, accent),
            (f"Model Risk Score: {score_pct:.1f}%", body_scale, thickness, COLOR_TEXT_LIGHT),
            (f"Processing FPS: {processing_fps:.1f}", body_scale, thickness, COLOR_TEXT_LIGHT),
        ]

    pad_x = max(12, int(14 * scale_ref))
    pad_y = max(10, int(12 * scale_ref))
    line_gap = max(7, int(9 * scale_ref))
    margin = border_thickness + max(8, int(10 * scale_ref))

    text_sizes = [cv2.getTextSize(txt, font, fscale, fthick)[0] for txt, fscale, fthick, _ in lines]
    box_w = min(disp_w - 2 * margin, max(sz[0] for sz in text_sizes) + 2 * pad_x + 8)
    box_h = sum(sz[1] for sz in text_sizes) + line_gap * (len(lines) - 1) + 2 * pad_y

    # Top-left HUD backdrop + left accent stripe
    _draw_filled_rect(
        canvas,
        (margin, margin),
        (margin + box_w, margin + box_h),
        COLOR_BG_DARK,
        alpha=0.80,
    )
    cv2.rectangle(
        canvas,
        (margin, margin),
        (margin + max(4, int(5 * scale_ref)), margin + box_h),
        accent,
        thickness=-1,
    )

    y_cursor = margin + pad_y
    for (txt, fscale, fthick, color), (_, th) in zip(lines, text_sizes):
        y_cursor += th
        cv2.putText(
            canvas,
            txt,
            (margin + pad_x + 4, y_cursor),
            font,
            fscale,
            color,
            fthick,
            cv2.LINE_AA,
        )
        y_cursor += line_gap

    # Prominent bottom warning banner on RISK
    if status == "RISK":
        warn_text = "WARNING: ABNORMAL CROWD MOVEMENT DETECTED"
        w_size, _ = cv2.getTextSize(warn_text, font, warn_scale, title_thickness)
        # Shrink font slightly if frame is narrow
        effective_scale = warn_scale
        max_warn_w = disp_w - 2 * (margin + 12)
        if w_size[0] > max_warn_w and w_size[0] > 0:
            effective_scale = warn_scale * (max_warn_w / float(w_size[0]))
            w_size, _ = cv2.getTextSize(warn_text, font, effective_scale, title_thickness)

        banner_h = w_size[1] + 2 * pad_y
        banner_y2 = disp_h - margin
        banner_y1 = max(margin + box_h + 6, banner_y2 - banner_h)
        _draw_filled_rect(
            canvas,
            (margin, banner_y1),
            (disp_w - margin, banner_y2),
            COLOR_BG_RISK,
            alpha=0.88,
        )
        cv2.rectangle(
            canvas,
            (margin, banner_y1),
            (disp_w - margin, banner_y2),
            COLOR_RISK,
            thickness=max(2, int(2 * scale_ref)),
        )
        text_x = max(margin + 8, (disp_w - w_size[0]) // 2)
        text_y = banner_y1 + (banner_y2 - banner_y1 + w_size[1]) // 2
        cv2.putText(
            canvas,
            warn_text,
            (text_x, text_y),
            font,
            effective_scale,
            COLOR_TEXT_LIGHT,
            title_thickness,
            cv2.LINE_AA,
        )

    # Full-frame status border drawn last so it frames everything cleanly
    cv2.rectangle(
        canvas,
        (0, 0),
        (disp_w - 1, disp_h - 1),
        accent,
        thickness=border_thickness,
    )

    return canvas


def annotate_frame(
    frame_bgr: np.ndarray,
    crowd_count: float,
    status: str,
    risk_score: Optional[float],
    processing_fps: float,
    buffer_len: int,
    window_size: int = 16,
) -> np.ndarray:
    """Annotate a copy of frame_bgr and return an RGB numpy array."""
    canvas_bgr = annotate_frame_canvas(
        frame_bgr=frame_bgr,
        crowd_count=crowd_count,
        status=status,
        risk_score=risk_score,
        processing_fps=processing_fps,
        buffer_len=buffer_len,
        window_size=window_size,
    )
    return cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)


def annotate_frame_with_jpeg(
    frame_bgr: np.ndarray,
    crowd_count: float,
    status: str,
    risk_score: Optional[float],
    processing_fps: float,
    buffer_len: int,
    window_size: int = 16,
    jpeg_quality: int = 82,
    compute_rgb: bool = True,
    raw_status: Optional[str] = None,
) -> tuple[Optional[np.ndarray], bytes]:
    """Annotate frame_bgr once and return (optional RGB array, JPEG bytes)."""
    canvas_bgr = annotate_frame_canvas(
        frame_bgr=frame_bgr,
        crowd_count=crowd_count,
        status=status,
        risk_score=risk_score,
        processing_fps=processing_fps,
        buffer_len=buffer_len,
        window_size=window_size,
        raw_status=raw_status,
    )
    ok, encoded = cv2.imencode(
        ".jpg", canvas_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]
    )
    jpeg_bytes = encoded.tobytes() if ok else b""
    rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB) if compute_rgb else None
    return rgb, jpeg_bytes
