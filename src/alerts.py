"""Alerting module: snapshot saving, buzzer alarm, JSONL logging, and Telegram Bot."""

from __future__ import annotations

import json
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import requests

from .detector import summarize_detections
from .types import AlertEvent, Detection


def _save_bgr_image(frame_bgr: np.ndarray, out_path: Path) -> bool:
    """Save a BGR numpy image to disk using OpenCV if installed, else Pillow."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import cv2

        return bool(cv2.imwrite(str(out_path), frame_bgr))
    except ImportError:
        try:
            from PIL import Image

            rgb = frame_bgr[:, :, ::-1]
            Image.fromarray(rgb.astype(np.uint8)).save(str(out_path))
            return True
        except Exception:
            return False


class Buzzer:
    """Cross-platform buzzer supporting Windows winsound, console bell, and Raspberry Pi GPIO."""

    def __init__(self, enabled: bool = True, mode: str = "auto", gpio_pin: int = 17) -> None:
        self.enabled = enabled
        self.mode = mode.strip().lower()
        self.gpio_pin = gpio_pin

    def _resolve_mode(self) -> str:
        if not self.enabled or self.mode == "none":
            return "none"
        if self.mode != "auto":
            return self.mode
        if sys.platform == "win32":
            return "winsound"
        return "console"

    def sound(self) -> bool:
        """Emit a short alarm tone; returns True if an alarm output was triggered."""
        mode = self._resolve_mode()
        if mode == "none":
            return False

        if mode == "winsound":
            try:
                import winsound

                for freq, duration_ms in ((1800, 180), (2400, 180), (1800, 220)):
                    winsound.Beep(freq, duration_ms)
                return True
            except Exception:
                # Fallback to console bell when audio device is unavailable
                print("\a[BUZZER] FIRE/SMOKE ALARM!", flush=True)
                return True

        if mode == "gpio":
            # Raspberry Pi future scope hook (Slide 9)
            try:
                import RPi.GPIO as GPIO  # type: ignore[import-not-found]

                GPIO.setwarnings(False)
                GPIO.setmode(GPIO.BCM)
                GPIO.setup(self.gpio_pin, GPIO.OUT)
                for _ in range(3):
                    GPIO.output(self.gpio_pin, GPIO.HIGH)
                    time.sleep(0.18)
                    GPIO.output(self.gpio_pin, GPIO.LOW)
                    time.sleep(0.12)
                return True
            except Exception:
                print(f"\a[BUZZER-GPIO pin {self.gpio_pin}] FIRE/SMOKE ALARM!", flush=True)
                return True

        # Console fallback (Linux / macOS / headless)
        print("\a[BUZZER] FIRE/SMOKE ALARM!", flush=True)
        return True


class TelegramNotifier:
    """Send fire/smoke alert messages and snapshots using the Telegram Bot API."""

    def __init__(
        self,
        bot_token: str = "",
        chat_id: str = "",
        enabled: bool = False,
        timeout_seconds: float = 10.0,
        session: requests.Session | None = None,
    ) -> None:
        self.bot_token = bot_token.strip()
        self.chat_id = chat_id.strip()
        self.enabled = enabled
        self.timeout_seconds = timeout_seconds
        self._session = session or requests.Session()

    @property
    def is_configured(self) -> bool:
        return bool(self.enabled and self.bot_token and self.chat_id)

    def send_alert(
        self,
        caption: str,
        snapshot_path: Path | str | None = None,
    ) -> tuple[bool, str | None]:
        """Send an alert photo (preferred) or text message to Telegram."""
        if not self.is_configured:
            return False, "Telegram not enabled or missing token/chat_id"

        base_url = f"https://api.telegram.org/bot{self.bot_token}"

        try:
            if snapshot_path is not None and Path(snapshot_path).exists():
                url = f"{base_url}/sendPhoto"
                with open(snapshot_path, "rb") as photo_file:
                    resp = self._session.post(
                        url,
                        data={"chat_id": self.chat_id, "caption": caption},
                        files={"photo": photo_file},
                        timeout=self.timeout_seconds,
                    )
            else:
                url = f"{base_url}/sendMessage"
                resp = self._session.post(
                    url,
                    data={"chat_id": self.chat_id, "text": caption},
                    timeout=self.timeout_seconds,
                )

            if resp.status_code == 200:
                payload = resp.json()
                if payload.get("ok"):
                    return True, None
                return False, str(payload.get("description", "Unknown Telegram API error"))

            return False, f"HTTP {resp.status_code}: {resp.text[:200]}"
        except Exception as exc:
            return False, str(exc)


class AlertManager:
    """Coordinates snapshot capture, alert logging, buzzer, and Telegram alerts."""

    def __init__(
        self,
        snapshot_dir: Path | str,
        log_dir: Path | str,
        buzzer: Buzzer | None = None,
        telegram: TelegramNotifier | None = None,
        async_dispatch: bool = True,
        on_alert: Callable[[AlertEvent], None] | None = None,
    ) -> None:
        self.snapshot_dir = Path(snapshot_dir)
        self.log_dir = Path(log_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / "alerts.jsonl"

        self.buzzer = buzzer or Buzzer(enabled=False)
        self.telegram = telegram or TelegramNotifier(enabled=False)
        self.async_dispatch = async_dispatch
        self.on_alert = on_alert

    def _build_caption(self, event: AlertEvent) -> str:
        classes = ", ".join(label.upper() for label in event.labels) or "HAZARD"
        return (
            f"FIRE/SMOKE ALERT DETECTED!\n"
            f"Classes: {classes}\n"
            f"Max confidence: {event.max_confidence:.2f}\n"
            f"Confirmed for: {event.consecutive_count} consecutive frames\n"
            f"Time (UTC): {event.timestamp_iso}"
        )

    def _append_log(self, event: AlertEvent) -> None:
        with self.log_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event.to_dict()) + "\n")

    def trigger(
        self,
        frame_bgr: np.ndarray,
        detections: list[Detection],
        frame_index: int,
        consecutive_count: int,
    ) -> AlertEvent:
        """Save snapshot, fire buzzer & Telegram alerts, and append to JSONL log."""
        now_dt = datetime.now(timezone.utc)
        stamp_file = now_dt.strftime("%Y%m%d_%H%M%S_%f")
        labels, max_conf = summarize_detections(detections)

        snapshot_path = self.snapshot_dir / f"alert_{stamp_file}_f{frame_index}.jpg"
        saved = _save_bgr_image(frame_bgr, snapshot_path)

        event = AlertEvent(
            timestamp_iso=now_dt.isoformat(),
            frame_index=frame_index,
            consecutive_count=consecutive_count,
            labels=labels,
            max_confidence=max_conf,
            detections=list(detections),
            snapshot_path=str(snapshot_path) if saved else None,
        )

        caption = self._build_caption(event)

        def _dispatch() -> None:
            event.buzzer_triggered = self.buzzer.sound()
            if self.telegram.is_configured:
                sent, err = self.telegram.send_alert(caption, event.snapshot_path)
                event.telegram_sent = sent
                event.telegram_error = err
            self._append_log(event)
            if self.on_alert is not None:
                self.on_alert(event)

        if self.async_dispatch:
            worker = threading.Thread(target=_dispatch, daemon=True)
            worker.start()
        else:
            _dispatch()

        return event
