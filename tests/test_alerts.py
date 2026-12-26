"""Unit tests for alert dispatching (snapshot, JSONL log, buzzer, Telegram)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from src.alerts import AlertManager, Buzzer, TelegramNotifier
from src.types import Detection


class TestAlerts(unittest.TestCase):
    def test_buzzer_disabled_returns_false(self) -> None:
        buzzer = Buzzer(enabled=False, mode="auto")
        self.assertFalse(buzzer.sound())

    def test_telegram_unconfigured_skips_http(self) -> None:
        session = MagicMock()
        notifier = TelegramNotifier(bot_token="", chat_id="", enabled=True, session=session)
        ok, err = notifier.send_alert("Test")
        self.assertFalse(ok)
        self.assertIsNotNone(err)
        session.post.assert_not_called()

    def test_telegram_send_photo_when_snapshot_exists(self) -> None:
        session = MagicMock()
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"ok": True}
        session.post.return_value = resp

        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "snap.jpg"
            snap.write_bytes(b"fake-jpg-bytes")
            notifier = TelegramNotifier(
                bot_token="123:ABC",
                chat_id="999",
                enabled=True,
                session=session,
            )
            ok, err = notifier.send_alert("Fire detected!", snap)
            self.assertTrue(ok)
            self.assertIsNone(err)
            called_url = session.post.call_args.args[0]
            self.assertTrue(called_url.endswith("/sendPhoto"))

    def test_alert_manager_saves_snapshot_and_logs_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap_dir = Path(tmp) / "snaps"
            log_dir = Path(tmp) / "logs"

            mock_buzzer = MagicMock()
            mock_buzzer.sound.return_value = True

            mock_telegram = MagicMock()
            mock_telegram.is_configured = True
            mock_telegram.send_alert.return_value = (True, None)

            manager = AlertManager(
                snapshot_dir=snap_dir,
                log_dir=log_dir,
                buzzer=mock_buzzer,
                telegram=mock_telegram,
                async_dispatch=False,
            )

            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            frame[:, :, 2] = 220
            dets = [Detection(label="fire", confidence=0.91, bbox=(10, 10, 80, 80))]

            event = manager.trigger(frame, dets, frame_index=12, consecutive_count=5)

            self.assertIsNotNone(event.snapshot_path)
            self.assertTrue(Path(event.snapshot_path).exists())
            self.assertTrue(event.buzzer_triggered)
            self.assertTrue(event.telegram_sent)
            mock_buzzer.sound.assert_called_once()
            mock_telegram.send_alert.assert_called_once()

            log_lines = (log_dir / "alerts.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(log_lines), 1)
            logged = json.loads(log_lines[0])
            self.assertEqual(logged["frame_index"], 12)
            self.assertEqual(logged["labels"], ["fire"])
            self.assertEqual(logged["consecutive_count"], 5)


if __name__ == "__main__":
    unittest.main()
