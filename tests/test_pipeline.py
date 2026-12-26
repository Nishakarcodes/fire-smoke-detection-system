"""End-to-end tests for HeuristicDemoDetector and FireSmokePipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from scripts.generate_sample_frames import make_demo_frame
from src.alerts import AlertManager, Buzzer, TelegramNotifier
from src.detector import HeuristicDemoDetector, _normalize_label
from src.pipeline import FireSmokePipeline
from src.verifier import ConsecutiveFrameVerifier


class TestPipelineEndToEnd(unittest.TestCase):
    def test_label_normalization(self) -> None:
        self.assertEqual(_normalize_label("Fire"), "fire")
        self.assertEqual(_normalize_label("flame_large"), "fire")
        self.assertEqual(_normalize_label("SMOKE"), "smoke")
        self.assertIsNone(_normalize_label("person"))

    def test_demo_detector_distinguishes_safe_and_hazard_frames(self) -> None:
        detector = HeuristicDemoDetector(conf_threshold=0.40)

        safe_frame = make_demo_frame(0)
        self.assertEqual(detector.detect(safe_frame), [])

        hazard_frame = make_demo_frame(6)
        dets = detector.detect(hazard_frame)
        labels = {d.label for d in dets}
        self.assertIn("fire", labels)
        self.assertIn("smoke", labels)

    def test_pipeline_triggers_single_alert_across_15_frame_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mock_buzzer = MagicMock(spec=Buzzer)
            mock_buzzer.sound.return_value = True

            alert_manager = AlertManager(
                snapshot_dir=Path(tmp) / "snaps",
                log_dir=Path(tmp) / "logs",
                buzzer=mock_buzzer,
                telegram=TelegramNotifier(enabled=False),
                async_dispatch=False,
            )

            pipeline = FireSmokePipeline(
                detector=HeuristicDemoDetector(conf_threshold=0.40),
                verifier=ConsecutiveFrameVerifier(required_frames=5, cooldown_seconds=30.0),
                alert_manager=alert_manager,
                preprocess_max_dim=640,
            )

            triggered_frames = []
            for idx in range(15):
                res = pipeline.process_frame(make_demo_frame(idx))
                self.assertEqual(res.annotated_frame.shape[2], 3)
                if res.alert_event is not None:
                    triggered_frames.append(idx)

            # Hazard starts at frame 3 -> 5th consecutive frame is index 7 (3,4,5,6,7)
            self.assertEqual(triggered_frames, [7])
            self.assertEqual(mock_buzzer.sound.call_count, 1)


if __name__ == "__main__":
    unittest.main()
