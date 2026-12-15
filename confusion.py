# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "matplotlib",
# ]
# ///
"""Compute confusion matrices comparing LLM judge and cosine>=0.85 against human labels."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt

TRUTHY = {"1", "true", "t", "yes", "y"}
FALSY = {"0", "false", "f", "no", "n"}


def parse_bool(val: str, field: str, row_id: str) -> bool:
    s = (val or "").strip().lower()
    if s in TRUTHY:
        return True
    if s in FALSY:
        return False
    raise ValueError(f"Row id={row_id}: invalid/empty {field!r} value {val!r}")


def load_joined(human_path: Path, results_path: Path, log_path: Path) -> list[dict[str, Any]]:
    with human_path.open("r", encoding="utf-8", newline="") as f:
        human_rows = list(csv.DictReader(f))
    with results_path.open("r", encoding="utf-8", newline="") as f:
        res_rows = list(csv.DictReader(f))

    res_by_id = {r["id"]: r for r in res_rows if "id" in r}
    res_by_key = {(r["text"], r["noise"], float(r["level"])): r for r in res_rows}
    log_by_text: dict[tuple[str, str], dict[str, Any]] = {}
    if log_path.is_file():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            log_by_text[(rec["original"].strip(), rec["final_english"].strip())] = rec

    joined: list[dict[str, Any]] = []
    missing_labels: list[str] = []
    for hr in human_rows:
        rid = hr["id"].strip()
        if not (hr.get("human_kept") or "").strip():
            missing_labels.append(rid)
            continue
        human_kept = parse_bool(hr["human_kept"], "human_kept", rid)
        matched = res_by_id.get(rid)
        if matched is None:
            rec = log_by_text.get((hr["original"].strip(), hr["final"].strip()))
            if rec is not None:
                matched = res_by_key.get((rec["text"], rec["noise"], float(rec["level"])))
        if matched is None:
            raise ValueError(f"Could not join human.csv row id={rid} with {results_path}")
        joined.append({
            "id": rid,
            "text": matched["text"],
            "noise": matched["noise"],
            "level": float(matched["level"]),
            "human": human_kept,
            "judge": parse_bool(matched["meaning_preserved"], "meaning_preserved", rid),
            "cosine_sim": float(matched["cosine_sim"]),
            "cosine_pred": float(matched["cosine_sim"]) >= 0.85,
        })

    if missing_labels:
        raise ValueError(
            f"{human_path} has empty human_kept values for id(s): {', '.join(missing_labels)}. "
            "Fill in human_kept (true/false, yes/no, or 1/0) and re-run confusion.py."
        )
    return joined


def compute_metrics(rows: list[dict[str, Any]], pred_key: str) -> dict[str, Any]:
    tp = sum(1 for r in rows if r["human"] and r[pred_key])
    fp = sum(1 for r in rows if not r["human"] and r[pred_key])
    fn = sum(1 for r in rows if r["human"] and not r[pred_key])
    tn = sum(1 for r in rows if not r["human"] and not r[pred_key])
    n = len(rows)
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "accuracy": acc, "precision": prec, "recall": rec}


def write_markdown(
    out_md: Path, rows: list[dict[str, Any]], m_judge: dict[str, Any], m_cos: dict[str, Any]
) -> str:
    if m_judge["accuracy"] > m_cos["accuracy"]:
        winner = (
            f"The **LLM Judge (`meaning_preserved`)** agrees more with humans "
            f"(accuracy {m_judge['accuracy']:.2%} vs {m_cos['accuracy']:.2%})."
        )
    elif m_cos["accuracy"] > m_judge["accuracy"]:
        winner = (
            f"**`cosine_sim >= 0.85`** agrees more with humans "
            f"(accuracy {m_cos['accuracy']:.2%} vs {m_judge['accuracy']:.2%})."
        )
    else:
        winner = (
            f"Both tie on accuracy ({m_judge['accuracy']:.2%}); "
            f"LLM Judge precision/recall = {m_judge['precision']:.2f}/{m_judge['recall']:.2f} vs "
            f"cosine>=0.85 = {m_cos['precision']:.2f}/{m_cos['recall']:.2f}."
        )

    lines = [
        "# Confusion Matrix Evaluation vs. Human Labels",
        "",
        f"Evaluated **{len(rows)}** rows (`Positive = meaning kept`).",
        "",
        "## Summary Metrics",
        "",
        "| Predictor | TP | FP | FN | TN | Accuracy | Precision | Recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Judge (`meaning_preserved`) | {m_judge['TP']} | {m_judge['FP']} | {m_judge['FN']} | {m_judge['TN']} | {m_judge['accuracy']:.3f} | {m_judge['precision']:.3f} | {m_judge['recall']:.3f} |",
        f"| Cosine (`cosine_sim >= 0.85`) | {m_cos['TP']} | {m_cos['FP']} | {m_cos['FN']} | {m_cos['TN']} | {m_cos['accuracy']:.3f} | {m_cos['precision']:.3f} | {m_cos['recall']:.3f} |",
        "",
        f"**Conclusion:** {winner}",
        "",
        "## Per-Row Comparison",
        "",
        "| id | text | noise | level | human_kept | judge | cosine_sim | cosine>=0.85 |",
        "| --- | --- | --- | ---: | --- | --- | ---: | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['id']} | {r['text']} | {r['noise']} | {r['level']} | "
            f"{r['human']} | {r['judge']} | {r['cosine_sim']:.4f} | {r['cosine_pred']} |"
        )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return winner


def draw_matrices(out_png: Path, m_judge: dict[str, Any], m_cos: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    specs = [
        (axes[0], "LLM Judge (meaning_preserved)", m_judge, "Blues"),
        (axes[1], "Cosine Threshold (cosine_sim >= 0.85)", m_cos, "Oranges"),
    ]
    for ax, title, m, cmap in specs:
        grid = [[m["TP"], m["FN"]], [m["FP"], m["TN"]]]
        labels = [["TP", "FN"], ["FP", "TN"]]
        vmax = max(1, max(m["TP"], m["FP"], m["FN"], m["TN"]))
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=vmax)
        for i in range(2):
            for j in range(2):
                val = grid[i][j]
                color = "white" if val > vmax * 0.55 else "black"
                ax.text(j, i, f"{labels[i][j]}\n{val}", ha="center", va="center", fontsize=13, fontweight="bold", color=color)
        ax.set_xticks([0, 1], ["Pred: Kept", "Pred: Lost"])
        ax.set_yticks([0, 1], ["Human: Kept", "Human: Lost"])
        ax.set_title(
            f"{title}\nAcc={m['accuracy']:.2f}  Prec={m['precision']:.2f}  Rec={m['recall']:.2f}",
            fontsize=10.5, fontweight="bold",
        )
    fig.suptitle("Agreement with Human Ratings (Positive = Meaning Kept)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute confusion matrices vs human.csv.")
    parser.add_argument("--human", type=Path, default=Path("results/human.csv"))
    parser.add_argument("--results", type=Path, default=Path("results/A.csv"))
    parser.add_argument("--log", type=Path, default=Path("runs/log-A.jsonl"))
    parser.add_argument("--out-md", type=Path, default=Path("results/confusion.md"))
    parser.add_argument("--out-png", type=Path, default=Path("results/confusion.png"))
    args = parser.parse_args(argv)

    try:
        rows = load_joined(args.human, args.results, args.log)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    m_judge = compute_metrics(rows, "judge")
    m_cos = compute_metrics(rows, "cosine_pred")
    winner = write_markdown(args.out_md, rows, m_judge, m_cos)
    draw_matrices(args.out_png, m_judge, m_cos)
    print(f"Saved {args.out_md} and {args.out_png}")
    print(winner)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
