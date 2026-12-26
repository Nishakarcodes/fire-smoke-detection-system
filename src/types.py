"""Shared data structures for the Fire and Smoke Detection System."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


TARGET_CLASSES = ("fire", "smoke")


@dataclass(frozen=True)
class Detection:
    """Single bounding-box prediction from a detector."""

    label: str  # "fire" or "smoke"
    confidence: float  # 0.0 - 1.0
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in frame pixel coordinates

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "bbox": list(self.bbox),
        }


@dataclass(frozen=True)
class VerificationState:
    """Result from the consecutive-frame verifier after processing one frame."""

    has_hazard: bool
    consecutive_count: int
    threshold: int
    is_alarm_active: bool
    should_trigger_alert: bool
    detected_labels: tuple[str, ...] = ()


@dataclass
class AlertEvent:
    """Structured record created whenever a verified alert fires."""

    timestamp_iso: str
    frame_index: int
    consecutive_count: int
    labels: list[str]
    max_confidence: float
    detections: list[Detection] = field(default_factory=list)
    snapshot_path: str | None = None
    buzzer_triggered: bool = False
    telegram_sent: bool = False
    telegram_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp_iso,
            "frame_index": self.frame_index,
            "consecutive_count": self.consecutive_count,
            "labels": self.labels,
            "max_confidence": round(float(self.max_confidence), 4),
            "detections": [d.to_dict() for d in self.detections],
            "snapshot_path": self.snapshot_path,
            "buzzer_triggered": self.buzzer_triggered,
            "telegram_sent": self.telegram_sent,
            "telegram_error": self.telegram_error,
        }


@dataclass
class FrameResult:
    """Full output of processing one video frame through the pipeline."""

    frame_index: int
    annotated_frame: Any  # numpy BGR ndarray
    detections: list[Detection]
    verification: VerificationState
    fps: float
    alert_event: AlertEvent | None = None
    detector_mode: str = "yolov8"
