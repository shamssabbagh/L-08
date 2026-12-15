# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = []
# ///
"""Run the parallel EN->FR->HE->EN Gemini translation + QA judge evaluation grid."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import threading
import time
from typing import Any

from gemini_client import JUDGE_MODEL, TRANSLATOR_MODEL, call_gemini, parse_judge_json, run_judge_tools
import noise

SEED = 42
MAX_WORKERS = 4
CONDITIONS = [("none", 0.0), ("char", 0.2), ("char", 0.4), ("word", 0.2), ("word", 0.4)]
CSV_FIELDS = [
    "text", "noise", "level", "translator_model", "judge_model",
    "cosine_sim", "levenshtein_sim", "judge_score", "meaning_preserved",
    "input_tokens", "output_tokens", "cost_usd", "seconds",
]


def load_prompts(version: str) -> dict[str, str]:
    vdir = Path("versions") / version
    return {
        "fr": (vdir / "translator-fr.md").read_text(encoding="utf-8").strip(),
        "he": (vdir / "translator-he.md").read_text(encoding="utf-8").strip(),
        "en": (vdir / "translator-en.md").read_text(encoding="utf-8").strip(),
        "judge": (Path("versions") / "judge.md").read_text(encoding="utf-8").strip(),
    }


def apply_noise(text: str, noise_type: str, level: float) -> str:
    if noise_type == "none" or level == 0.0:
        return text
    return noise.char_noise(text, level, SEED) if noise_type == "char" else noise.word_noise(text, level, SEED)


def _sum_opt(values: list[int | float | None], ndigits: int | None = None) -> int | float | str:
    present = [v for v in values if v is not None]
    return "" if not present else (round(sum(present), ndigits) if ndigits is not None else sum(present))


def run_one(
    version: str, text_path: Path, noise_type: str, level: float, prompts: dict[str, str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    original = text_path.read_text(encoding="utf-8").strip()
    noisy_input = apply_noise(original, noise_type, level)

    r_fr = call_gemini(TRANSLATOR_MODEL, prompts["fr"], noisy_input)
    r_he = call_gemini(TRANSLATOR_MODEL, prompts["he"], r_fr.text)
    r_en = call_gemini(TRANSLATOR_MODEL, prompts["en"], r_he.text)

    metrics = run_judge_tools(text_path, r_en.text)
    judge_input = (
        "Precomputed judge_tools.py metrics are provided below; do not run tools.\n\n"
        f"ORIGINAL:\n{original}\n\nFINAL:\n{r_en.text}\n\n"
        f"JUDGE_TOOLS_METRICS:\n{json.dumps(metrics)}"
    )
    r_judge = call_gemini(JUDGE_MODEL, prompts["judge"], judge_input)
    verdict = parse_judge_json(r_judge.text)

    steps = [r_fr, r_he, r_en, r_judge]
    in_tok = _sum_opt([s.input_tokens for s in steps])
    out_tok = _sum_opt([s.output_tokens for s in steps])
    cost = _sum_opt([s.cost_usd for s in steps], ndigits=6)
    elapsed = round(time.perf_counter() - t0, 2)

    row = {
        "text": text_path.name, "noise": noise_type, "level": level,
        "translator_model": TRANSLATOR_MODEL, "judge_model": JUDGE_MODEL,
        "cosine_sim": metrics["cosine_sim"], "levenshtein_sim": metrics["levenshtein_sim"],
        "judge_score": verdict.get("score"), "meaning_preserved": verdict.get("meaning_preserved"),
        "input_tokens": in_tok, "output_tokens": out_tok, "cost_usd": cost, "seconds": elapsed,
    }
    log_entry = {
        "version": version, "seed": SEED, **row,
        "conversation_ids": {
            "fr": r_fr.conversation_id, "he": r_he.conversation_id,
            "en": r_en.conversation_id, "judge": r_judge.conversation_id,
        },
        "original": original, "noisy_input": noisy_input,
        "french": r_fr.text, "hebrew": r_he.text, "final_english": r_en.text,
        "metrics": metrics, "judge": verdict,
    }
    return row, log_entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Gemini translation evaluation grid.")
    parser.add_argument("--version", required=True, choices=["A", "B"], help="Prompt version")
    args = parser.parse_args(argv)

    prompts = load_prompts(args.version)
    text_files = sorted(Path("texts").glob("t*.txt"))
    if not text_files:
        raise SystemExit("No texts/t*.txt files found.")

    Path("runs").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    log_path = Path("runs") / f"log-{args.version}.jsonl"
    csv_path = Path("results") / f"{args.version}.csv"
    log_path.write_text("", encoding="utf-8")

    jobs = [(tp, nt, lv) for tp in text_files for nt, lv in CONDITIONS]
    order = {(tp.name, nt, lv): i for i, (tp, nt, lv) in enumerate(jobs)}
    rows: list[dict[str, Any]] = []
    io_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = [pool.submit(run_one, args.version, tp, nt, lv, prompts) for tp, nt, lv in jobs]
        for fut in as_completed(futs):
            row, log_entry = fut.result()
            with io_lock:
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
                rows.append(row)
            print(
                f"[{len(rows)}/{len(jobs)}] {row['text']} {row['noise']} {row['level']}: "
                f"cos={row['cosine_sim']} lev={row['levenshtein_sim']} "
                f"score={row['judge_score']} ({row['seconds']}s)",
                flush=True,
            )

    rows.sort(key=lambda r: order[(r["text"], r["noise"], r["level"])])
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {csv_path} and {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
