"""Video input helpers and frame annotation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from .types import Detection, VerificationState


# BGR colors for OpenCV drawing
COLOR_FIRE_BGR = (30, 60, 235)       # Bright red-orange
COLOR_SMOKE_BGR = (210, 175, 110)    # Cool slate-blue
COLOR_SAFE_BGR = (60, 180, 75)       # Green
COLOR_WARN_BGR = (0, 180, 255)       # Amber
COLOR_ALARM_BGR = (0, 0, 230)        # Alert red
COLOR_DARK_BG_BGR = (25, 25, 30)


def resize_frame(frame_bgr: np.ndarray, max_dim: int = 640) -> np.ndarray:
    """Resize frame while preserving aspect ratio (pre-processing step)."""
    if frame_bgr is None or max_dim <= 0:
        return frame_bgr

    height, width = frame_bgr.shape[:2]
    longest = max(height, width)
    if longest <= max_dim:
        return frame_bgr

    scale = max_dim / float(longest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))

    try:
        import cv2

        return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    except ImportError:
        from PIL import Image

        rgb = frame_bgr[:, :, ::-1]
        resized = Image.fromarray(rgb.astype(np.uint8)).resize((new_w, new_h))
        return np.asarray(resized)[:, :, ::-1].copy()


def _color_for_label(label: str) -> tuple[int, int, int]:
    return COLOR_FIRE_BGR if label == "fire" else COLOR_SMOKE_BGR


def _status_text_and_color(
    state: VerificationState,
) -> tuple[str, tuple[int, int, int]]:
    if state.is_alarm_active:
        classes = "/".join(lbl.upper() for lbl in state.detected_labels) or "HAZARD"
        return f"ALERT! {classes} ({state.consecutive_count}/{state.threshold})", COLOR_ALARM_BGR
    if state.has_hazard:
        return f"VERIFYING ({state.consecutive_count}/{state.threshold})", COLOR_WARN_BGR
    return f"SAFE (0/{state.threshold})", COLOR_SAFE_BGR


def draw_annotations(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    state: VerificationState,
    fps: float = 0.0,
    detector_mode: str = "yolov8",
) -> np.ndarray:
    """Overlay bounding boxes and status HUD onto a copy of the frame."""
    canvas = frame_bgr.copy()
    status_text, status_color = _status_text_and_color(state)
    hud_right = f"FPS: {fps:.1f} | {detector_mode.upper()}"

    try:
        import cv2

        h, w = canvas.shape[:2]
        # Bounding boxes
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = _color_for_label(det.label)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            caption = f"{det.label.upper()} {det.confidence:.2f}"
            (tw, th), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            tag_y1 = max(0, y1 - th - baseline - 6)
            tag_y2 = tag_y1 + th + baseline + 6
            cv2.rectangle(canvas, (x1, tag_y1), (min(w, x1 + tw + 8), tag_y2), color, -1)
            cv2.putText(
                canvas,
                caption,
                (x1 + 4, tag_y2 - baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # Top HUD banner
        cv2.rectangle(canvas, (0, 0), (w, 34), COLOR_DARK_BG_BGR, -1)
        cv2.circle(canvas, (16, 17), 7, status_color, -1)
        cv2.putText(
            canvas,
            status_text,
            (30, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            status_color,
            2,
            cv2.LINE_AA,
        )
        (rw, _), _ = cv2.getTextSize(hud_right, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        if w > rw + 220:
            cv2.putText(
                canvas,
                hud_right,
                (w - rw - 10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (220, 220, 225),
                1,
                cv2.LINE_AA,
            )

        # Red border pulse when alarm is active
        if state.is_alarm_active:
            cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), COLOR_ALARM_BGR, 5)
        return canvas
    except ImportError:
        # Pillow fallback so annotation works cleanly without OpenCV
        from PIL import Image, ImageDraw

        rgb = Image.fromarray(canvas[:, :, ::-1].astype(np.uint8))
        draw = ImageDraw.Draw(rgb)
        w, h = rgb.size

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            bgr = _color_for_label(det.label)
            rgb_color = (bgr[2], bgr[1], bgr[0])
            draw.rectangle([x1, y1, x2, y2], outline=rgb_color, width=3)
            caption = f"{det.label.upper()} {det.confidence:.2f}"
            ty = max(0, y1 - 16)
            draw.rectangle([x1, ty, min(w, x1 + len(caption) * 7 + 8), ty + 16], fill=rgb_color)
            draw.text((x1 + 4, ty + 2), caption, fill=(255, 255, 255))

        st_rgb = (status_color[2], status_color[1], status_color[0])
        draw.rectangle([0, 0, w, 30], fill=(25, 25, 30))
        draw.text((10, 8), f"{status_text}   |   {hud_right}", fill=st_rgb)
        if state.is_alarm_active:
            draw.rectangle([0, 0, w - 1, h - 1], outline=(230, 0, 0), width=4)

        return np.asarray(rgb)[:, :, ::-1].copy()


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_image_source(source: int | str) -> bool:
    if isinstance(source, int):
        return False
    return Path(source).suffix.lower() in IMAGE_EXTENSIONS


def iter_video_frames(source: int | str) -> Iterator[np.ndarray]:
    """Yield BGR frames from a webcam, IP camera (RTSP/HTTP), video, or image file."""
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python is required to read cameras or videos. Run: pip install -r requirements.txt"
        ) from exc

    if is_image_source(source):
        img = cv2.imread(str(source))
        if img is None:
            raise RuntimeError(f"Could not read image source: {source}")
        yield img
        return

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield frame
    finally:
        cap.release()
