"""Evaluation metrics formatting and Slide 8-style grouped bar chart generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np


# Sample values directly from Slide 8 of the PPT (clearly marked as sample placeholders)
PPT_SAMPLE_METRICS = {
    "source": "PPT Slide 8 sample values — replace with your actual trained YOLOv8n evaluation results.",
    "fire": {"precision": 0.88, "recall": 0.82, "map50": 0.87},
    "smoke": {"precision": 0.85, "recall": 0.79, "map50": 0.84},
}


def save_metrics_json(metrics: Mapping, out_path: Path | str) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return path


def plot_metrics_chart(
    metrics: Mapping,
    out_path: Path | str,
    title: str = "Fire & Smoke Detection Performance (YOLOv8n)",
) -> Path:
    """Create a grouped bar chart comparing Fire vs Smoke (Precision, Recall, mAP@0.5)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib is required for plotting charts. Run: pip install matplotlib") from exc

    labels = ["Precision", "Recall", "mAP@0.5"]
    fire_vals = [
        float(metrics["fire"]["precision"]),
        float(metrics["fire"]["recall"]),
        float(metrics["fire"]["map50"]),
    ]
    smoke_vals = [
        float(metrics["smoke"]["precision"]),
        float(metrics["smoke"]["recall"]),
        float(metrics["smoke"]["map50"]),
    ]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bars_fire = ax.bar(x - width / 2, fire_vals, width, label="Fire", color="#f29b91")
    bars_smoke = ax.bar(x + width / 2, smoke_vals, width, label="Smoke", color="#9cb6e0")

    ax.set_ylabel("Score")
    ax.set_title(title, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)

    for bars in (bars_fire, bars_smoke):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    source_note = metrics.get("source")
    if source_note:
        fig.text(0.02, 0.01, str(source_note), fontsize=8, color="#555555")

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
