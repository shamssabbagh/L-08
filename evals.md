# Translation Evaluation Report (`evals.md`)

## 1. Setup
- **Agents & Models:** Isolated `EN→FR→HE→EN` loop (`translator-fr`, `translator-he`, `translator-en` on `gemini-4-hydrogen-low`) + independent QA `judge` (`gemini-4-neon-low`) via `agy` CLI (80 unique conversations per version), scored by [judge_tools.py](judge_tools.py) (`minishlab/potion-base-8M` Model2Vec + `rapidfuzz` Levenshtein).
- **Test Set (Psychology, fictitious names only):** [t1.txt](texts/t1.txt) (academic abstract, 85w), [t2.txt](texts/t2.txt) (news item, 84w), [t3.txt](texts/t3.txt) (idiom-rich informal, 84w), [t4.txt](texts/t4.txt) (factual with 2 names, 5 numbers, 1 date, 2 negations, 86w).
- **Noise Grid & Prompts:** 4 texts × 5 conditions (`none 0%`, `char 20%/40%`, `word 20%/40%`, `seed=42` via [noise.py](noise.py), applied before `translator-fr` only) = 20 cases/version; Version A (1-line prompt) vs. Version B (silent entity/number/date/negation checklist).

## 2. Results
Mean metrics across the 4 texts from [results/A.csv](results/A.csv) and [results/B.csv](results/B.csv) (see plot [results/noise-A.png](results/noise-A.png)):

| Condition | A `cos` | B `cos` | A `lev` | B `lev` | A `judge` (/5) | B `judge` (/5) | A `kept` | B `kept` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `none 0%` | 0.9469 | 0.9386 | 0.7928 | 0.7567 | 4.00 | 4.00 | 4/4 | 4/4 |
| `char 20%` | 0.9389 | 0.9298 | 0.7858 | 0.7811 | 2.75 | 2.50 | 2/4 | 1/4 |
| `char 40%` | 0.9385 | 0.9425 | 0.7935 | 0.7881 | 3.00 | 3.25 | 3/4 | 3/4 |
| `word 20%` | 0.7563 | 0.7627 | 0.6535 | 0.6502 | 1.00 | 1.00 | 0/4 | 0/4 |
| `word 40%` | 0.3710 | 0.3989 | 0.5205 | 0.5207 | 1.00 | 1.00 | 0/4 | 0/4 |
| **Overall** | **0.7903** | **0.7945** | **0.7092** | **0.6993** | **2.35** | **2.35** | **9/20** | **8/20** |

- **Human Calibration ([results/confusion.md](results/confusion.md), [results/confusion.png](results/confusion.png)):** On 10 blind-rated rows from [results/human.csv](results/human.csv), LLM judge (`meaning_preserved`) and `cosine_sim >= 0.85` tie at **40% accuracy** (judge Prec/Rec `0.25/0.25`; cosine `0.33/0.50`), exposing systematic disagreement between strict entity/detail rubrics and holistic human judgments.
- **A/B Test ([results/ab.md](results/ab.md)):** Paired sign-flip permutation test (`10,000` flips, `seed=0`) fails to reject $H_0$ on both `judge_score` ($\Delta = 0.0000$, $p = 0.6274$, $d = 0.000$) and `cosine_sim` ($\Delta = +0.0042$, $p = 0.2174$, $d = +0.185$).

## 3. When Each Metric Lies
- **`levenshtein_sim`:** Lies whenever a tiny character change flips a critical word or entity (e.g., `ORIG` vs `R3` scored `0.7595` — higher than the faithful paraphrase `R1` at `0.7342` — despite losing `"not"` and changing `Cohen` to `Kahn`).
- **`cosine_sim` (Model2Vec):** Lies on polarity flips and subtle factual/entity substitutions that keep the same topic vocabulary (scoring `0.8142` on reversed `R3` and `~0.94–0.98` on char-noise outputs with corrupted names or `"meal breaks"` instead of `"breathing breaks"`).
- **`judge_score` / `meaning_preserved`:** Lies when its rubric calibration diverges from human tolerance — either over-penalizing minor spelling/wording drift or passing clean-looking paraphrases that drop nuance (only `40%` agreement on `human.csv`).

## 4. 10/90 Audit (From `results/A.csv` & `results/B.csv`)
- **Total run spend (40 loops = 160 calls):** `1,710,136` input + `115,422` output = **`1,825,558` tokens** (`890,061` in A; `935,497` in B; `cost_usd` unavailable from `agy` CLI quota metering).
- **Product vs. Testing split:** Clean Version A product translations (`4` `none 0%` loops × `3/4` translator share = `12/160` calls = **7.5%**) account for **~140,842 tokens (~7.7%)**, while testing/evaluation calls (40 judge calls, 16 A noise-grid reruns, and all 20 Version B A/B loops = `148/160` calls = **92.5%**) account for **~1,684,716 tokens (~92.3%)** — confirming the **10/90 rule** of eval-heavy AI engineering.

## 5. Limits
Only **4 short texts** (all in psychology), **10 human labels** from a single rater (with no inter-annotator check), **1 repeat per condition** (`seed=42`, no multi-seed variance), and no per-call USD cost telemetry from `agy`.

## 6. Next Steps for the Homework
1. Inspect the 6 judge-vs-human disagreements in [results/confusion.md](results/confusion.md) to align the human labeling guide and `judge.md` rubric (e.g., spelling drift vs. meaning loss).
2. Expand the test set to 15–20 diverse texts across genres/domains and run 3+ noise seeds per condition for tighter confidence intervals.
3. Add a targeted **Version C** (explicit typo-recovery instruction before translation) and log per-step token/cost breakdowns separately for translators vs. judge.
