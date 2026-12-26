"""Central configuration for the Fire and Smoke Detection System."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional at runtime
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def parse_video_source(raw: str | int) -> int | str:
    """Convert numeric strings like '0' into integer camera indices."""
    if isinstance(raw, int):
        return raw
    stripped = str(raw).strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


@dataclass
class AppConfig:
    """Runtime settings aligned with the project PPT methodology."""

    # Model & inference
    model_path: Path = PROJECT_ROOT / "models" / "best.pt"
    img_size: int = 640
    conf_threshold: float = 0.40
    iou_threshold: float = 0.45
    device: str = ""  # "" lets Ultralytics auto-select CUDA/MPS/CPU
    demo_mode: bool = False

    # Input source (webcam index, RTSP/HTTP URL, or file path)
    video_source: int | str = 0

    # Verification (Slide 5 & Slide 7: alert only after 5 consecutive frames)
    consecutive_frames: int = 5
    alert_cooldown_seconds: float = 30.0

    # Buzzer settings
    buzzer_enabled: bool = True
    buzzer_mode: str = "auto"  # auto | winsound | console | gpio | none
    buzzer_gpio_pin: int = 17

    # Telegram Bot settings
    telegram_enabled: bool = False
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    # Output directories
    snapshot_dir: Path = PROJECT_ROOT / "outputs" / "snapshots"
    log_dir: Path = PROJECT_ROOT / "outputs" / "logs"
    save_annotated_video: bool = False

    # Display
    show_window: bool = True
    window_name: str = "Fire & Smoke Detection System (YOLOv8)"

    def ensure_output_dirs(self) -> None:
        """Create output directories if they do not exist."""
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, env_file: Path | str | None = None) -> "AppConfig":
        """Load configuration from `.env` (if present) and process environment."""
        if env_file is None:
            default_env = PROJECT_ROOT / ".env"
            if default_env.exists():
                load_dotenv(default_env)
        else:
            load_dotenv(env_file)

        model_raw = os.getenv("MODEL_PATH", "models/best.pt")
        model_path = Path(model_raw)
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path

        snapshot_raw = os.getenv("SNAPSHOT_DIR", "outputs/snapshots")
        snapshot_dir = Path(snapshot_raw)
        if not snapshot_dir.is_absolute():
            snapshot_dir = PROJECT_ROOT / snapshot_dir

        log_raw = os.getenv("LOG_DIR", "outputs/logs")
        log_dir = Path(log_raw)
        if not log_dir.is_absolute():
            log_dir = PROJECT_ROOT / log_dir

        return cls(
            model_path=model_path,
            img_size=int(os.getenv("IMG_SIZE", "640")),
            conf_threshold=float(os.getenv("CONF_THRESHOLD", "0.40")),
            iou_threshold=float(os.getenv("IOU_THRESHOLD", "0.45")),
            device=os.getenv("DEVICE", ""),
            video_source=parse_video_source(os.getenv("VIDEO_SOURCE", "0")),
            consecutive_frames=int(os.getenv("CONSECUTIVE_FRAMES", "5")),
            alert_cooldown_seconds=float(os.getenv("ALERT_COOLDOWN_SECONDS", "30")),
            buzzer_enabled=_parse_bool(os.getenv("BUZZER_ENABLED"), True),
            buzzer_mode=os.getenv("BUZZER_MODE", "auto").strip().lower(),
            buzzer_gpio_pin=int(os.getenv("BUZZER_GPIO_PIN", "17")),
            telegram_enabled=_parse_bool(os.getenv("TELEGRAM_ENABLED"), False),
            telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
            telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
            snapshot_dir=snapshot_dir,
            log_dir=log_dir,
            save_annotated_video=_parse_bool(os.getenv("SAVE_ANNOTATED_VIDEO"), False),
        )
