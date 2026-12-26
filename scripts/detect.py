"""Main real-time Fire and Smoke Detection CLI.

Implements the PPT pipeline (Slides 5 & 7):
    Video Input -> Pre-process -> YOLOv8 Model -> Verify (5 frames) -> Alert

Examples:
    # Real-time webcam detection using trained YOLOv8 weights
    python scripts/detect.py --source 0 --weights models/best.pt

    # IP camera (RTSP or HTTP stream)
    python scripts/detect.py --source rtsp://user:pass@192.168.1.10:554/stream

    # Video clip without display window, saving annotated video
    python scripts/detect.py --source sample.mp4 --no-display --save-video

    # Demo mode (heuristic fallback — verifies pipeline without trained weights)
    python scripts/detect.py --source 0 --demo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import AppConfig, parse_video_source
from src.alerts import AlertManager, Buzzer, TelegramNotifier
from src.detector import build_detector
from src.pipeline import FireSmokePipeline
from src.types import AlertEvent
from src.video_io import is_image_source, iter_video_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time Fire and Smoke Detection System (YOLOv8 + OpenCV)"
    )
    parser.add_argument("--source", type=str, default=None, help="Webcam index (0), RTSP/HTTP URL, video, or image path")
    parser.add_argument("--weights", type=str, default=None, help="Path to trained YOLOv8 best.pt")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference / resize max dimension (default: 640)")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold (default: 0.40)")
    parser.add_argument("--iou", type=float, default=None, help="NMS IoU threshold (default: 0.45)")
    parser.add_argument("--device", type=str, default=None, help="Device: cpu, 0, mps (default: auto)")
    parser.add_argument("--frames", type=int, default=None, help="Consecutive frames required before alert (default: 5)")
    parser.add_argument("--cooldown", type=float, default=None, help="Seconds between repeated alerts (default: 30)")
    parser.add_argument("--demo", action="store_true", help="Use heuristic fallback detector (no weights needed)")
    parser.add_argument("--no-display", action="store_true", help="Run headless without opening an OpenCV window")
    parser.add_argument("--save-video", action="store_true", help="Save annotated video to outputs/annotated_output.mp4")
    parser.add_argument("--no-buzzer", action="store_true", help="Disable audio/GPIO buzzer alarm")
    parser.add_argument("--telegram", action="store_true", help="Force-enable Telegram Bot alerts from .env")
    return parser.parse_args()


def _on_alert(event: AlertEvent) -> None:
    classes = ", ".join(lbl.upper() for lbl in event.labels)
    print(
        f"[ALERT] Frame {event.frame_index} | {classes} | "
        f"conf={event.max_confidence:.2f} | streak={event.consecutive_count} | "
        f"snapshot={event.snapshot_path} | buzzer={event.buzzer_triggered} | "
        f"telegram={event.telegram_sent}"
        + (f" ({event.telegram_error})" if event.telegram_error else ""),
        flush=True,
    )


def main() -> int:
    args = parse_args()
    cfg = AppConfig.from_env()

    if args.source is not None:
        cfg.video_source = parse_video_source(args.source)
    if args.weights is not None:
        cfg.model_path = Path(args.weights)
    if args.imgsz is not None:
        cfg.img_size = args.imgsz
    if args.conf is not None:
        cfg.conf_threshold = args.conf
    if args.iou is not None:
        cfg.iou_threshold = args.iou
    if args.device is not None:
        cfg.device = args.device
    if args.frames is not None:
        cfg.consecutive_frames = args.frames
    if args.cooldown is not None:
        cfg.alert_cooldown_seconds = args.cooldown
    if args.demo:
        cfg.demo_mode = True
    if args.no_display:
        cfg.show_window = False
    if args.save_video:
        cfg.save_annotated_video = True
    if args.no_buzzer:
        cfg.buzzer_enabled = False
    if args.telegram:
        cfg.telegram_enabled = True

    cfg.ensure_output_dirs()

    print("=== Fire and Smoke Detection System ===")
    print(f"Source      : {cfg.video_source}")
    print(f"Mode        : {'DEMO HEURISTIC (not YOLOv8)' if cfg.demo_mode else f'YOLOv8 ({cfg.model_path})'}")
    print(f"Threshold   : conf={cfg.conf_threshold:.2f}, iou={cfg.iou_threshold:.2f}, imgsz={cfg.img_size}")
    print(f"Verification: {cfg.consecutive_frames} consecutive frames | cooldown={cfg.alert_cooldown_seconds:.0f}s")
    print(f"Alerts      : buzzer={'ON' if cfg.buzzer_enabled else 'OFF'} ({cfg.buzzer_mode}), telegram={'ON' if cfg.telegram_enabled else 'OFF'}")
    print("Press 'q' or ESC in the display window to quit.\n")

    detector = build_detector(
        model_path=cfg.model_path,
        demo_mode=cfg.demo_mode,
        img_size=cfg.img_size,
        conf_threshold=cfg.conf_threshold,
        iou_threshold=cfg.iou_threshold,
        device=cfg.device,
    )

    from src.verifier import ConsecutiveFrameVerifier

    verifier = ConsecutiveFrameVerifier(
        required_frames=cfg.consecutive_frames,
        cooldown_seconds=cfg.alert_cooldown_seconds,
    )
    buzzer = Buzzer(enabled=cfg.buzzer_enabled, mode=cfg.buzzer_mode, gpio_pin=cfg.buzzer_gpio_pin)
    telegram = TelegramNotifier(
        bot_token=cfg.telegram_bot_token,
        chat_id=cfg.telegram_chat_id,
        enabled=cfg.telegram_enabled,
    )
    alert_manager = AlertManager(
        snapshot_dir=cfg.snapshot_dir,
        log_dir=cfg.log_dir,
        buzzer=buzzer,
        telegram=telegram,
        async_dispatch=True,
        on_alert=_on_alert,
    )
    pipeline = FireSmokePipeline(
        detector=detector,
        verifier=verifier,
        alert_manager=alert_manager,
        preprocess_max_dim=cfg.img_size,
    )

    writer = None
    cv2 = None
    if cfg.show_window or cfg.save_annotated_video or is_image_source(cfg.video_source):
        import cv2 as _cv2

        cv2 = _cv2

    single_image = is_image_source(cfg.video_source)
    alerts_fired = 0
    frames_processed = 0

    try:
        for raw_frame in iter_video_frames(cfg.video_source):
            result = pipeline.process_frame(raw_frame)
            frames_processed += 1
            if result.alert_event is not None:
                alerts_fired += 1

            annotated = result.annotated_frame

            if cfg.save_annotated_video and not single_image and cv2 is not None:
                if writer is None:
                    h, w = annotated.shape[:2]
                    out_video = cfg.log_dir.parent / "annotated_output.mp4"
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_video), fourcc, 20.0, (w, h))
                    print(f"Saving annotated video to: {out_video}")
                writer.write(annotated)

            if single_image and cv2 is not None:
                out_img = cfg.snapshot_dir / "latest_image_result.jpg"
                cv2.imwrite(str(out_img), annotated)
                print(f"Saved annotated image to: {out_img}")
                print(f"Detections: {[d.to_dict() for d in result.detections]}")

            if cfg.show_window and cv2 is not None:
                cv2.imshow(cfg.window_name, annotated)
                wait_ms = 0 if single_image else 1
                key = cv2.waitKey(wait_ms) & 0xFF
                if key in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        if writer is not None:
            writer.release()
        if cv2 is not None and cfg.show_window:
            cv2.destroyAllWindows()

    print(f"\nDone. Processed {frames_processed} frame(s), triggered {alerts_fired} alert(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
