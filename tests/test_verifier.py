"""Unit tests for the 5-frame consecutive verification logic."""

from __future__ import annotations

import unittest

from src.types import Detection
from src.verifier import ConsecutiveFrameVerifier


def _fire(conf: float = 0.85) -> list[Detection]:
    return [Detection(label="fire", confidence=conf, bbox=(10, 10, 60, 60))]


def _smoke(conf: float = 0.75) -> list[Detection]:
    return [Detection(label="smoke", confidence=conf, bbox=(20, 20, 90, 90))]


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class TestConsecutiveFrameVerifier(unittest.TestCase):
    def test_triggers_only_on_fifth_consecutive_frame(self) -> None:
        clock = FakeClock()
        v = ConsecutiveFrameVerifier(required_frames=5, cooldown_seconds=30.0, clock=clock)

        for expected in range(1, 5):
            state = v.update(_fire())
            self.assertEqual(state.consecutive_count, expected)
            self.assertFalse(state.is_alarm_active)
            self.assertFalse(state.should_trigger_alert)

        fifth = v.update(_smoke())
        self.assertEqual(fifth.consecutive_count, 5)
        self.assertTrue(fifth.is_alarm_active)
        self.assertTrue(fifth.should_trigger_alert)
        self.assertEqual(fifth.detected_labels, ("smoke",))

    def test_clean_frame_resets_counter(self) -> None:
        v = ConsecutiveFrameVerifier(required_frames=5, cooldown_seconds=30.0)
        for _ in range(4):
            v.update(_fire())
        self.assertEqual(v.count, 4)

        clean = v.update([])
        self.assertEqual(clean.consecutive_count, 0)
        self.assertFalse(clean.is_alarm_active)
        self.assertFalse(clean.should_trigger_alert)

        after = v.update(_fire())
        self.assertEqual(after.consecutive_count, 1)
        self.assertFalse(after.should_trigger_alert)

    def test_cooldown_suppresses_repeated_alerts(self) -> None:
        clock = FakeClock()
        v = ConsecutiveFrameVerifier(required_frames=5, cooldown_seconds=10.0, clock=clock)

        for _ in range(4):
            v.update(_fire())
        first_alert = v.update(_fire())
        self.assertTrue(first_alert.should_trigger_alert)

        clock.advance(5.0)
        suppressed = v.update(_fire())
        self.assertTrue(suppressed.is_alarm_active)
        self.assertFalse(suppressed.should_trigger_alert)

        clock.advance(5.1)
        second_alert = v.update(_fire())
        self.assertTrue(second_alert.is_alarm_active)
        self.assertTrue(second_alert.should_trigger_alert)

    def test_invalid_parameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            ConsecutiveFrameVerifier(required_frames=0)
        with self.assertRaises(ValueError):
            ConsecutiveFrameVerifier(cooldown_seconds=-1.0)


if __name__ == "__main__":
    unittest.main()
