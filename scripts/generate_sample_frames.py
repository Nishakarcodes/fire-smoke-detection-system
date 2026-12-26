"""Generate synthetic test frames (and optional MP4) for instant demoing.

Creates a 15-frame sequence simulating:
    - Frames 0..2  : Clean safe background
    - Frames 3..11 : Growing orange/red flame + drifting gray smoke plume
    - Frames 12..14: Cleared safe scene again

Runs with NumPy + Pillow only; if OpenCV is installed it also writes
`outputs/demo_fire_smoke.mp4`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def make_demo_frame(frame_idx: int, width: int = 640, height: int = 360) -> np.ndarray:
    """Return a synthetic BGR uint8 frame with optional fire and smoke shapes."""
    img = Image.new("RGB", (width, height), (36, 44, 58))
    draw = ImageDraw.Draw(img)

    # Subtle room floor & wall lines
    draw.rectangle([0, height - 90, width, height], fill=(55, 50, 48))
    draw.line([(0, height - 90), (width, height - 90)], fill=(90, 82, 78), width=3)

    if 3 <= frame_idx <= 11:
        t = frame_idx - 3
        cx = width // 2 + int(8 * np.sin(t * 0.9))
        base_y = height - 90

        # Drifting gray smoke cloud above flame
        smoke_cx = cx + 22 + t * 4
        smoke_cy = base_y - 110 - t * 6
        for dx, dy, rad in ((-26, 8, 34), (0, -10, 44), (28, 4, 36), (12, -32, 32)):
            draw.ellipse(
                [
                    smoke_cx + dx - rad,
                    smoke_cy + dy - rad,
                    smoke_cx + dx + rad,
                    smoke_cy + dy + rad,
                ],
                fill=(158, 162, 166),
            )

        # Bright orange/red outer flame + yellow inner core
        flame_h = 85 + (t % 3) * 14
        flame_w = 42 + (t % 2) * 8
        draw.polygon(
            [
                (cx - flame_w, base_y),
                (cx - flame_w // 2, base_y - flame_h // 2),
                (cx, base_y - flame_h),
                (cx + flame_w // 2, base_y - flame_h // 2),
                (cx + flame_w, base_y),
            ],
            fill=(240, 82, 24),
        )
        draw.polygon(
            [
                (cx - flame_w // 2, base_y),
                (cx, base_y - int(flame_h * 0.65)),
                (cx + flame_w // 2, base_y),
            ],
            fill=(255, 200, 50),
        )

    rgb = np.asarray(img, dtype=np.uint8)
    return rgb[:, :, ::-1].copy()  # Convert RGB -> BGR


def main() -> int:
    frames_dir = PROJECT_ROOT / "outputs" / "demo_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for idx in range(15):
        bgr = make_demo_frame(idx)
        frames.append(bgr)
        rgb = bgr[:, :, ::-1]
        Image.fromarray(rgb).save(frames_dir / f"frame_{idx:03d}.png")

    print(f"Generated {len(frames)} demo PNG frames in: {frames_dir}")

    try:
        import cv2

        mp4_path = PROJECT_ROOT / "outputs" / "demo_fire_smoke.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        h, w = frames[0].shape[:2]
        writer = cv2.VideoWriter(str(mp4_path), fourcc, 5.0, (w, h))
        for frame in frames:
            writer.write(frame)
        writer.release()
        print(f"Generated demo video in: {mp4_path}")
    except ImportError:
        print("OpenCV not installed — skipped MP4 export (PNG frames are ready).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
