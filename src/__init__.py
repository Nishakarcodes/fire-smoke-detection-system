"""Core package for the Fire and Smoke Detection System."""

from .alerts import AlertManager, Buzzer, TelegramNotifier
from .detector import BaseDetector, HeuristicDemoDetector, YOLOv8Detector, build_detector
from .pipeline import FireSmokePipeline
from .types import AlertEvent, Detection, FrameResult, VerificationState
from .verifier import ConsecutiveFrameVerifier

__all__ = [
    "AlertEvent",
    "AlertManager",
    "BaseDetector",
    "Buzzer",
    "ConsecutiveFrameVerifier",
    "Detection",
    "FireSmokePipeline",
    "FrameResult",
    "HeuristicDemoDetector",
    "TelegramNotifier",
    "VerificationState",
    "YOLOv8Detector",
    "build_detector",
]
