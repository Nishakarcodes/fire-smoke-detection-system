"""Train YOLOv8n on a labelled fire and smoke dataset (matches PPT Slide 7).

Default hyperparameters mirror Slide 7:
    - Model : yolov8n.pt
    - Epochs: 50
    - Image : 640
    - Classes: fire, smoke (configured in configs/data.yaml)

Example:
    python scripts/train.py --data configs/data.yaml --epochs 50 --batch 16
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8n for Fire & Smoke Detection")
    parser.add_argument("--data", type=str, default=str(PROJECT_ROOT / "configs" / "data.yaml"), help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base YOLOv8 checkpoint")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs (PPT default: 50)")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (-1 for AutoBatch)")
    parser.add_argument("--device", type=str, default="", help="Training device: '', '0', 'cpu'")
    parser.add_argument("--project", type=str, default=str(PROJECT_ROOT / "runs"), help="Output runs folder")
    parser.add_argument("--name", type=str, default="fire_smoke_yolov8n", help="Run name")
    parser.add_argument("--export-onnx", action="store_true", help="Export best.pt to ONNX after training")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics is not installed. Run: pip install -r requirements.txt", file=sys.stderr)
        return 1

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: Dataset config not found: {data_path}", file=sys.stderr)
        return 1

    print(f"Starting YOLOv8 training: model={args.model}, epochs={args.epochs}, imgsz={args.imgsz}")
    model = YOLO(args.model)

    train_kwargs = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": args.project,
        "name": args.name,
        "patience": 15,
        "plots": True,
    }
    if args.device:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)

    save_dir = Path(getattr(results, "save_dir", Path(args.project) / args.name))
    best_src = save_dir / "weights" / "best.pt"
    best_dst = PROJECT_ROOT / "models" / "best.pt"
    best_dst.parent.mkdir(parents=True, exist_ok=True)

    if best_src.exists():
        shutil.copy2(best_src, best_dst)
        print(f"\nCopied best weights to: {best_dst}")
    else:
        print(f"\nWARNING: Expected best weights not found at {best_src}")

    if args.export_onnx and best_dst.exists():
        print("Exporting model to ONNX format...")
        trained = YOLO(str(best_dst))
        trained.export(format="onnx", imgsz=args.imgsz)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
