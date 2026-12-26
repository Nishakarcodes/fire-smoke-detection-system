"""Fire and smoke detectors: primary YOLOv8 detector + heuristic demo fallback."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable

import numpy as np

from .types import Detection, TARGET_CLASSES


def _normalize_label(raw_name: str) -> str | None:
    """Map model class names to canonical 'fire' or 'smoke' labels."""
    name = raw_name.strip().lower()
    if name in TARGET_CLASSES:
        return name
    if "fire" in name or "flame" in name:
        return "fire"
    if "smoke" in name:
        return "smoke"
    return None


class BaseDetector(ABC):
    """Interface shared by YOLOv8 and demo heuristic detectors."""

    mode_name: str = "base"

    @abstractmethod
    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Run detection on a BGR numpy image frame."""


class YOLOv8Detector(BaseDetector):
    """Real-time fire and smoke detector powered by Ultralytics YOLOv8."""

    mode_name: str = "yolov8"

    def __init__(
        self,
        model_path: Path | str,
        img_size: int = 640,
        conf_threshold: float = 0.40,
        iou_threshold: float = 0.45,
        device: str = "",
    ) -> None:
        self.model_path = Path(model_path)
        self.img_size = img_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained YOLOv8 weights not found at '{self.model_path}'.\n"
                "Train a model using notebooks/train_yolov8_colab.ipynb or scripts/train.py "
                "and place best.pt in models/best.pt.\n"
                "To test the pipeline right now without weights, pass --demo."
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is not installed. Run: pip install -r requirements.txt"
            ) from exc

        self.model = YOLO(str(self.model_path))

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Run YOLOv8 inference on a BGR frame and return fire/smoke boxes."""
        kwargs = {
            "imgsz": self.img_size,
            "conf": self.conf_threshold,
            "iou": self.iou_threshold,
            "verbose": False,
        }
        if self.device:
            kwargs["device"] = self.device

        results = self.model.predict(source=frame_bgr, **kwargs)
        detections: list[Detection] = []

        if not results:
            return detections

        res = results[0]
        names = getattr(res, "names", {}) or getattr(self.model, "names", {})
        boxes = getattr(res, "boxes", None)
        if boxes is None:
            return detections

        height, width = frame_bgr.shape[:2]

        for box in boxes:
            cls_id = int(box.cls[0].item())
            raw_label = str(names.get(cls_id, cls_id)) if isinstance(names, dict) else str(names[cls_id])
            label = _normalize_label(raw_label)
            if label is None:
                continue

            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = (int(round(v)) for v in box.xyxy[0].tolist())
            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(x1 + 1, min(x2, width))
            y2 = max(y1 + 1, min(y2, height))

            detections.append(Detection(label=label, confidence=conf, bbox=(x1, y1, x2, y2)))

        return detections


class HeuristicDemoDetector(BaseDetector):
    """Lightweight NumPy-only fallback detector for demoing the pipeline.

    NOTE: This is NOT a deep learning model and is intended ONLY for verifying
    the end-to-end camera -> verify -> alert pipeline before placing a trained
    YOLOv8 `best.pt` model in `models/`. Like Chen et al. (2004) in the PPT's
    literature review, color rules can be fooled by warm-colored objects.
    """

    mode_name: str = "demo-heuristic"

    def __init__(
        self,
        conf_threshold: float = 0.40,
        min_fire_pixels: int = 350,
        min_smoke_pixels: int = 900,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.min_fire_pixels = min_fire_pixels
        self.min_smoke_pixels = min_smoke_pixels

    def _mask_to_bbox(
        self,
        mask: np.ndarray,
        min_pixels: int,
        label: str,
        confidence: float,
    ) -> Detection | None:
        pixel_count = int(np.count_nonzero(mask))
        if pixel_count < min_pixels or confidence < self.conf_threshold:
            return None

        ys, xs = np.nonzero(mask)
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        return Detection(label=label, confidence=min(0.99, confidence), bbox=(x1, y1, x2, y2))

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Detect bright warm flame regions and dense low-saturation smoke haze."""
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
            return []

        b = frame_bgr[:, :, 0].astype(np.float32)
        g = frame_bgr[:, :, 1].astype(np.float32)
        r = frame_bgr[:, :, 2].astype(np.float32)

        total_pixels = float(frame_bgr.shape[0] * frame_bgr.shape[1])

        # Fire heuristic: very bright red/orange/yellow flame pixels (R >= G > B)
        fire_mask = (
            (r >= 200)
            & (g >= 80)
            & (b <= 140)
            & (r >= g)
            & ((r - b) >= 85)
        )

        # Smoke heuristic: mid-bright neutral gray pixels excluding pure white background
        max_c = np.maximum(np.maximum(r, g), b)
        min_c = np.minimum(np.minimum(r, g), b)
        spread = max_c - min_c
        smoke_mask = (
            (max_c >= 120)
            & (max_c <= 215)
            & (min_c >= 105)
            & (spread <= 22)
        )

        detections: list[Detection] = []

        fire_ratio = float(np.count_nonzero(fire_mask)) / max(1.0, total_pixels)
        fire_conf = min(0.95, 0.45 + fire_ratio * 12.0)
        fire_det = self._mask_to_bbox(fire_mask, self.min_fire_pixels, "fire", fire_conf)
        if fire_det is not None:
            detections.append(fire_det)

        smoke_ratio = float(np.count_nonzero(smoke_mask)) / max(1.0, total_pixels)
        # Ignore scenes where almost the entire frame is uniformly gray
        if smoke_ratio < 0.65:
            smoke_conf = min(0.88, 0.42 + smoke_ratio * 4.0)
            smoke_det = self._mask_to_bbox(smoke_mask, self.min_smoke_pixels, "smoke", smoke_conf)
            if smoke_det is not None:
                detections.append(smoke_det)

        return detections


def build_detector(
    model_path: Path | str,
    demo_mode: bool = False,
    img_size: int = 640,
    conf_threshold: float = 0.40,
    iou_threshold: float = 0.45,
    device: str = "",
) -> BaseDetector:
    """Factory that constructs YOLOv8Detector (default) or HeuristicDemoDetector."""
    if demo_mode:
        return HeuristicDemoDetector(conf_threshold=conf_threshold)

    return YOLOv8Detector(
        model_path=model_path,
        img_size=img_size,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        device=device,
    )


def summarize_detections(detections: Iterable[Detection]) -> tuple[list[str], float]:
    """Return sorted unique labels and maximum confidence for a detection batch."""
    det_list = list(detections)
    if not det_list:
        return [], 0.0
    labels = sorted({d.label for d in det_list})
    max_conf = max(d.confidence for d in det_list)
    return labels, max_conf
