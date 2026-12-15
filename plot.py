# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "matplotlib",
# ]
# ///
"""Plot mean translation quality metrics across character and word noise levels."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


def load_means(csv_path: Path) -> dict[tuple[str, float], dict[str, float]]:
    buckets: dict[tuple[str, float], dict[str, list[float]]] = defaultdict(
        lambda: {"cosine_sim": [], "levenshtein_sim": [], "judge_norm": []}
    )
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["noise"], float(row["level"]))
            buckets[key]["cosine_sim"].append(float(row["cosine_sim"]))
            buckets[key]["levenshtein_sim"].append(float(row["levenshtein_sim"]))
            buckets[key]["judge_norm"].append(float(row["judge_score"]) / 5.0)
    return {
        k: {m: mean(vals) for m, vals in metrics.items()}
        for k, metrics in buckets.items()
    }


def draw_plot(csv_path: Path, out_path: Path, title: str) -> None:
    means = load_means(csv_path)
    levels = [0.0, 0.2, 0.4]
    x_pct = [int(lv * 100) for lv in levels]
    series = [
        ("cosine_sim", "cosine_sim (Model2Vec)", "#2563eb", "o"),
        ("levenshtein_sim", "levenshtein_sim", "#16a34a", "s"),
        ("judge_norm", "judge_score / 5", "#dc2626", "^"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for ax, noise_kind, panel_title in [
        (axes[0], "char", "Character Noise"),
        (axes[1], "word", "Word Noise"),
    ]:
        for key, label, color, marker in series:
            ys = [
                means[("none", 0.0) if lv == 0.0 else (noise_kind, lv)][key]
                for lv in levels
            ]
            ax.plot(x_pct, ys, marker=marker, linewidth=2.2, markersize=7, color=color, label=label)
            for x, y in zip(x_pct, ys):
                dy = -14 if (x == 0 and key == "judge_norm") else 7
                ax.annotate(
                    f"{y:.2f}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, dy),
                    ha="center",
                    fontsize=8.5,
                    color=color,
                )
        ax.set_title(panel_title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Noise Level (%)", fontsize=10.5)
        ax.set_xticks(x_pct)
        ax.set_xlim(-3, 43)
        ax.set_ylim(0.0, 1.08)
        ax.grid(True, linestyle="--", alpha=0.4)

    axes[0].set_ylabel("Score (0–1, mean over 4 texts)", fontsize=10.5)
    axes[1].legend(loc="lower left", frameon=True, fontsize=9.5)
    fig.suptitle(title, fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot noise robustness curves from results CSV.")
    parser.add_argument("--csv", type=Path, default=Path("results/A.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/noise-A.png"))
    parser.add_argument("--title", default="Translation Loop Robustness — Version A (Gemini)")
    args = parser.parse_args(argv)
    draw_plot(args.csv, args.out, args.title)
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
