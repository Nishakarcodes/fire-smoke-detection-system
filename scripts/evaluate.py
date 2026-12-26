"""Evaluate trained YOLOv8n model and generate Slide 8-style metrics chart.

Examples:
    # Evaluate real trained weights on validation/test set
    python scripts/evaluate.py --weights models/best.pt --data configs/data.yaml --split test

    # Preview the chart format using the PPT Slide 8 sample values
    python scripts/evaluate.py --plot-sample
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import PPT_SAMPLE_METRICS, plot_metrics_chart, save_metrics_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 Fire & Smoke model")
    parser.add_argument("--weights", type=str, default=str(PROJECT_ROOT / "models" / "best.pt"))
    parser.add_argument("--data", type=str, default=str(PROJECT_ROOT / "configs" / "data.yaml"))
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "outputs"))
    parser.add_argument("--plot-sample", action="store_true", help="Plot Slide 8 sample values (placeholder preview)")
    return parser.parse_args()


def _extract_class_metrics(val_results) -> dict:
    """Extract per-class Precision, Recall, and mAP@0.5 for fire and smoke."""
    names = getattr(val_results, "names", {0: "fire", 1: "smoke"})
    box = val_results.box

    metrics: dict = {
        "source": "Evaluated with Ultralytics YOLOv8",
        "overall": {
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "map50": round(float(box.map50), 4),
            "map50_95": round(float(box.map), 4),
        },
        "fire": {"precision": 0.0, "recall": 0.0, "map50": 0.0},
        "smoke": {"precision": 0.0, "recall": 0.0, "map50": 0.0},
    }

    for idx, cls_name in names.items():
        key = str(cls_name).strip().lower()
        if key not in ("fire", "smoke"):
            continue
        p, r, ap50, _ap = box.class_result(int(idx))
        metrics[key] = {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "map50": round(float(ap50), 4),
        }

    return metrics


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_sample:
        json_path = save_metrics_json(PPT_SAMPLE_METRICS, out_dir / "metrics_sample.json")
        chart_path = plot_metrics_chart(
            PPT_SAMPLE_METRICS,
            out_dir / "metrics_sample_chart.png",
            title="Fire & Smoke Detection (PPT Sample Values)",
        )
        print(f"Saved sample JSON : {json_path}")
        print(f"Saved sample chart: {chart_path}")
        return 0

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics is not installed. Run: pip install -r requirements.txt", file=sys.stderr)
        return 1

    weights = Path(args.weights)
    if not weights.exists():
        print(f"ERROR: Weights not found at {weights}", file=sys.stderr)
        return 1

    model = YOLO(str(weights))
    val_results = model.val(data=args.data, split=args.split, imgsz=args.imgsz)
    metrics = _extract_class_metrics(val_results)

    json_path = save_metrics_json(metrics, out_dir / "metrics.json")
    chart_path = plot_metrics_chart(metrics, out_dir / "metrics_chart.png")

    print(f"\nSaved metrics JSON : {json_path}")
    print(f"Saved metrics chart: {chart_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
