"""Consecutive-frame verification logic (matches PPT Slide 5 & Slide 7).

An alert is sent ONLY if fire or smoke persists for `required_frames`
consecutive frames (default: 5), reducing single-frame false positives.
"""

from __future__ import annotations

import time
from typing import Callable, Iterable

from .types import Detection, VerificationState


class ConsecutiveFrameVerifier:
    """Debounce raw detections by requiring consecutive positive frames."""

    def __init__(
        self,
        required_frames: int = 5,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if required_frames < 1:
            raise ValueError("required_frames must be >= 1")
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be >= 0")

        self.required_frames = required_frames
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock or time.monotonic

        self._count = 0
        self._last_alert_time: float | None = None

    @property
    def count(self) -> int:
        return self._count

    def reset(self) -> None:
        """Reset consecutive counter and cooldown state."""
        self._count = 0
        self._last_alert_time = None

    def update(self, detections: Iterable[Detection]) -> VerificationState:
        """Update verifier state for the latest frame's detections."""
        det_list = list(detections)
        labels = tuple(sorted({d.label for d in det_list}))
        has_hazard = len(det_list) > 0

        if has_hazard:
            self._count += 1
        else:
            self._count = 0

        is_alarm_active = self._count >= self.required_frames
        should_trigger_alert = False

        if is_alarm_active:
            now = self._clock()
            if (
                self._last_alert_time is None
                or (now - self._last_alert_time) >= self.cooldown_seconds
            ):
                should_trigger_alert = True
                self._last_alert_time = now

        return VerificationState(
            has_hazard=has_hazard,
            consecutive_count=self._count,
            threshold=self.required_frames,
            is_alarm_active=is_alarm_active,
            should_trigger_alert=should_trigger_alert,
            detected_labels=labels,
        )
