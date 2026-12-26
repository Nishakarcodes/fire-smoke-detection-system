"""End-to-end Fire and Smoke Detection Pipeline (PPT Slide 5).

Pipeline stages:
    Video Input -> Pre-process -> YOLOv8 Model -> Verify (5 frames) -> Alert
"""

from __future__ import annotations

import time

import numpy as np

from .alerts import AlertManager
from .detector import BaseDetector
from .types import FrameResult
from .verifier import ConsecutiveFrameVerifier
from .video_io import draw_annotations, resize_frame


class FireSmokePipeline:
    """Runs frame-by-frame preprocessing, detection, 5-frame verification, and alerting."""

    def __init__(
        self,
        detector: BaseDetector,
        verifier: ConsecutiveFrameVerifier | None = None,
        alert_manager: AlertManager | None = None,
        preprocess_max_dim: int = 640,
        clock=None,
    ) -> None:
        self.detector = detector
        self.verifier = verifier or ConsecutiveFrameVerifier(required_frames=5)
        self.alert_manager = alert_manager
        self.preprocess_max_dim = preprocess_max_dim
        self._clock = clock or time.perf_counter

        self._frame_index = 0
        self._prev_time: float | None = None
        self._ema_fps: float = 0.0

    def reset(self) -> None:
        self._frame_index = 0
        self._prev_time = None
        self._ema_fps = 0.0
        self.verifier.reset()

    def process_frame(self, frame_bgr: np.ndarray) -> FrameResult:
        """Execute all pipeline stages on a single input frame."""
        now = self._clock()
        if self._prev_time is not None:
            dt = max(1e-6, now - self._prev_time)
            inst_fps = 1.0 / dt
            self._ema_fps = inst_fps if self._ema_fps == 0.0 else (0.85 * self._ema_fps + 0.15 * inst_fps)
        self._prev_time = now

        # Stage 1: Pre-process (resize preserving aspect ratio)
        processed = resize_frame(frame_bgr, max_dim=self.preprocess_max_dim)

        # Stage 2: Detect fire and smoke bounding boxes + confidence scores
        detections = self.detector.detect(processed)

        # Stage 3: Verify (alert only if fire/smoke stays for N consecutive frames)
        state = self.verifier.update(detections)

        # Stage 4: Annotate frame for HUD display and alert snapshot
        annotated = draw_annotations(
            processed,
            detections,
            state,
            fps=self._ema_fps,
            detector_mode=self.detector.mode_name,
        )

        # Stage 5: Trigger buzzer + Telegram + snapshot log when verified
        alert_event = None
        if state.should_trigger_alert and self.alert_manager is not None:
            alert_event = self.alert_manager.trigger(
                frame_bgr=annotated,
                detections=detections,
                frame_index=self._frame_index,
                consecutive_count=state.consecutive_count,
            )

        result = FrameResult(
            frame_index=self._frame_index,
            annotated_frame=annotated,
            detections=detections,
            verification=state,
            fps=self._ema_fps,
            alert_event=alert_event,
            detector_mode=self.detector.mode_name,
        )
        self._frame_index += 1
        return result
