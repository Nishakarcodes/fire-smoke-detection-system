"""Quick utility to verify Telegram Bot credentials from .env."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import AppConfig
from src.alerts import TelegramNotifier


def main() -> int:
    cfg = AppConfig.from_env()
    notifier = TelegramNotifier(
        bot_token=cfg.telegram_bot_token,
        chat_id=cfg.telegram_chat_id,
        enabled=True,
    )
    if not notifier.is_configured:
        print(
            "ERROR: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is missing.\n"
            "Copy .env.example to .env and set both values first.",
            file=sys.stderr,
        )
        return 1

    ok, err = notifier.send_alert(
        "Test message from Fire and Smoke Detection System (YOLOv8)."
    )
    if ok:
        print("SUCCESS: Telegram test message delivered.")
        return 0
    print(f"FAILED: {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
