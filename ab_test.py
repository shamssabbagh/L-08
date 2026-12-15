"""Paired permutation A/B test comparing results/A.csv vs results/B.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import random
from statistics import mean, stdev
from typing import Any

N_PERMS = 10_000
SEED = 0
ALPHA = 0.05


def load_by_key(csv_path: Path) -> dict[tuple[str, str, float], dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return {(r["text"], r["noise"], float(r["level"])): r for r in csv.DictReader(f)}


def paired_perm_test(a_vals: list[float], b_vals: list[float], n_perms: int = N_PERMS, seed: int = SEED) -> dict[str, float]:
    diffs = [b - a for a, b in zip(a_vals, b_vals)]
    n = len(diffs)
    mean_a = mean(a_vals)
    mean_b = mean(b_vals)
    obs_diff = mean(diffs)
    sd_diff = stdev(diffs) if n > 1 else 0.0
    effect = obs_diff / sd_diff if sd_diff > 0 else 0.0

    rng = random.Random(seed)
    ge_count = 0
    threshold = obs_diff - 1e-12
    for _ in range(n_perms):
        perm_mean = sum(d if rng.getrandbits(1) else -d for d in diffs) / n
        if perm_mean >= threshold:
            ge_count += 1
    p_value = (ge_count + 1) / (n_perms + 1)
    return {
        "n": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": obs_diff,
        "sd_diff": sd_diff,
        "effect_size": effect,
        "p_value": p_value,
    }


def build_conclusion(res: dict[str, dict[str, float]]) -> str:
    j, c = res["judge_score"], res["cosine_sim"]
    j_sig = j["p_value"] < ALPHA
    c_sig = c["p_value"] < ALPHA
    if j_sig and c_sig:
        return (
            f"We reject H0: Version B significantly outperforms Version A on both judge_score "
            f"(Δ={j['mean_diff']:+.4f}, p={j['p_value']:.4f}) and cosine_sim (Δ={c['mean_diff']:+.4f}, p={c['p_value']:.4f})."
        )
    if j_sig or c_sig:
        winner = "judge_score" if j_sig else "cosine_sim"
        other = "cosine_sim" if j_sig else "judge_score"
        return (
            f"Evidence is mixed: we reject H0 on {winner} (p={res[winner]['p_value']:.4f}) "
            f"but fail to reject H0 on {other} (p={res[other]['p_value']:.4f}) at α={ALPHA}."
        )
    return (
        f"We fail to reject H0 at α={ALPHA}: Version B does not significantly improve over Version A on "
        f"judge_score (Δ={j['mean_diff']:+.4f}, p={j['p_value']:.4f}, d={j['effect_size']:+.3f}) "
        f"or cosine_sim (Δ={c['mean_diff']:+.4f}, p={c['p_value']:.4f}, d={c['effect_size']:+.3f})."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired permutation test for Version A vs Version B.")
    parser.add_argument("--a", dest="path_a", type=Path, default=Path("results/A.csv"))
    parser.add_argument("--b", dest="path_b", type=Path, default=Path("results/B.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/ab.md"))
    args = parser.parse_args(argv)

    rows_a = load_by_key(args.path_a)
    rows_b = load_by_key(args.path_b)
    keys = sorted(set(rows_a) & set(rows_b))
    if len(keys) != len(rows_a) or len(keys) != len(rows_b):
        raise SystemExit(f"Key mismatch: A={len(rows_a)}, B={len(rows_b)}, paired={len(keys)}")

    metrics = ["judge_score", "cosine_sim"]
    results: dict[str, dict[str, float]] = {}
    for m in metrics:
        a_vals = [float(rows_a[k][m]) for k in keys]
        b_vals = [float(rows_b[k][m]) for k in keys]
        results[m] = paired_perm_test(a_vals, b_vals)

    conclusion = build_conclusion(results)
    lines = [
        "# A/B Paired Permutation Test — Version A vs. Version B",
        "",
        f"- **Pairing:** `{len(keys)}` pairs matched on `(text, noise, level)` from `results/A.csv` and `results/B.csv`.",
        "- **Null hypothesis ($H_0$):** Version B is not better than Version A ($\\mu_{B - A} \\le 0$).",
        f"- **Test:** One-sided paired sign-flip permutation test (`{N_PERMS:,}` flips, `seed = {SEED}`).",
        "",
        "| Metric | Mean A | Mean B | Mean Diff (B − A) | SD Diff | Effect Size (mean/sd) | One-sided p |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics:
        r = results[m]
        lines.append(
            f"| `{m}` | {r['mean_a']:.4f} | {r['mean_b']:.4f} | {r['mean_diff']:+.4f} | "
            f"{r['sd_diff']:.4f} | {r['effect_size']:+.4f} | {r['p_value']:.4f} |"
        )
    lines.extend(["", "## Conclusion", "", conclusion, ""])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
