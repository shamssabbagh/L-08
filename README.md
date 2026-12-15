# L08 — Psychology Translation Robustness & Evaluation

An evaluation study measuring how well a multi-hop LLM translation pipeline preserves meaning, factual entities, numbers, dates, and negations across clean and noisy psychology texts, how well automated metrics agree with human judgment, and whether a structured checklist prompt improves translation quality.

See the full evaluation report in [evals.md](evals.md).

## 1. Goal & Translation Loop

Each input passage passes through an isolated three-step back-translation loop:

```text
Original English ──▶ [Noise (once)] ──▶ French ──▶ Hebrew ──▶ Final English
                                                                    │
Original English ───────────────────────────────────────────────────┴──▶ Automated Metrics + QA Judge
```

- **Back-translation loop:** `English → French → Hebrew → English` (`translator-fr` → `translator-he` → `translator-en`).
- **Noise placement:** Noise is applied once before `translator-fr` (`seed = 42` via `noise.py`).
- **Evaluation:** The final English text is compared directly against the clean original English text—never seeing intermediate French or Hebrew outputs.

## 2. Experimental Setup

### Psychology Test Set (4 Texts, Fictitious Names Only)

| File | Genre | Words | Focus |
| --- | --- | ---: | --- |
| [texts/t1.txt](texts/t1.txt) | Academic abstract | 85 | Guided breathing breaks and cognitive fatigue |
| [texts/t2.txt](texts/t2.txt) | News item | 84 | School district pilot sleep-coaching initiative |
| [texts/t3.txt](texts/t3.txt) | Informal / idiom-rich | 84 | Procrastination and cognitive coaching idioms |
| [texts/t4.txt](texts/t4.txt) | Factual summary | 86 | Social anxiety study (2 names, 5 numbers, 1 date, 2 negations) |

### Noise Conditions (5 Levels × 4 Texts = 20 Cases / Version)

- **`none 0%`**: Clean baseline.
- **`char 20%`**, **`char 40%`**: Character-level perturbations (QWERTY neighbor replacement, character deletion, or adjacent letter swap).
- **`word 20%`**, **`word 40%`**: Random replacement of English words with unrelated vocabulary words.

### Isolated Translators, Judge & Metrics

- **Gemini via `agy` CLI (`gemini_client.py`):** Every translation hop and every judge call runs as a separate, non-interactive `agy -p` call with a fresh conversation context and tools disabled (`4` calls per loop = `80` unique conversations per version, `160` total).
  - **Translators (`EN→FR`, `FR→HE`, `HE→EN`):** `gemini-4-hydrogen-low`
  - **Independent QA Judge ([versions/judge.md](versions/judge.md)):** `gemini-4-neon-low`, receiving only the original text, final English text, and precomputed similarity scores, and returning a structured JSON verdict (`score` 1–5, `meaning_preserved`, `names_ok`, `numbers_ok`, `negation_ok`, `invented`, and a one-line reason).
- **Automated similarity (`judge_tools.py`):**
  - **Model2Vec** (`minishlab/potion-base-8M`) cosine similarity (`cosine_sim`)
  - **`rapidfuzz`** normalized Levenshtein similarity (`levenshtein_sim`)

## 3. Prompt Versions: A vs. B

- **Version A ([versions/A/](versions/A/)):** Minimal one-line instruction (*"Translate the text you receive from X to Y. Output only the translation."*).
- **Version B ([versions/B/](versions/B/)):** Structured `ROLE / TASK / FORMAT` prompt instructing the translator to silently list every person/organization name, number, date, and negation, translate faithfully and naturally, silently verify every listed item survived, and output only the final translation.

## 4. Key Findings

### Character vs. Word Noise

Mean scores across the 4 texts from [results/A.csv](results/A.csv) and [results/B.csv](results/B.csv):

| Condition | A `cosine_sim` | B `cosine_sim` | A `levenshtein_sim` | B `levenshtein_sim` | A `judge` (/5) | B `judge` (/5) | A `kept` | B `kept` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `none 0%` | 0.9469 | 0.9386 | 0.7928 | 0.7567 | 4.00 | 4.00 | 4/4 | 4/4 |
| `char 20%` | 0.9389 | 0.9298 | 0.7858 | 0.7811 | 2.75 | 2.50 | 2/4 | 1/4 |
| `char 40%` | 0.9385 | 0.9425 | 0.7935 | 0.7881 | 3.00 | 3.25 | 3/4 | 3/4 |
| `word 20%` | 0.7563 | 0.7627 | 0.6535 | 0.6502 | 1.00 | 1.00 | 0/4 | 0/4 |
| `word 40%` | 0.3710 | 0.3989 | 0.5205 | 0.5207 | 1.00 | 1.00 | 0/4 | 0/4 |
| **Overall** | **0.7903** | **0.7945** | **0.7092** | **0.6993** | **2.35** | **2.35** | **9/20** | **8/20** |

- **Character noise is largely absorbed on surface/embedding metrics:** Even at 40% character noise, `cosine_sim` stays near `0.94` and `levenshtein_sim` near `0.79`, though the QA judge drops from `4.00/5` (`4/4` kept) to `2.50–3.25/5` (`1/4–3/4` kept) when entity names or key phrases drift.
- **Word noise causes severe collapse:** Replacing 20%–40% of words drops `cosine_sim` to `0.76` (20%) and `0.37–0.40` (40%), drops `levenshtein_sim` to `0.65` and `0.52`, and floors `judge_score` at `1.00/5` with `0/4` texts preserving meaning.

![Translation Loop Robustness — Version A](results/noise-A.png)

### Agreement with Human Labels

Evaluated on 10 blind-rated rows from [results/human.csv](results/human.csv) (`Positive = meaning kept`; full breakdown in [results/confusion.md](results/confusion.md)):

| Predictor | TP | FP | FN | TN | Accuracy | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LLM Judge (`meaning_preserved`) | 1 | 3 | 3 | 3 | 0.400 | 0.250 | 0.250 |
| Cosine (`cosine_sim >= 0.85`) | 2 | 4 | 2 | 2 | 0.400 | 0.333 | 0.500 |

Both predictors tie at **40.0% accuracy**, showing notable disagreement between strict rubric/embedding signals and holistic human judgments.

### Paired A/B Test (Version A vs. Version B)

One-sided paired sign-flip permutation test across all 20 `(text, noise, level)` pairs (`10,000` flips, `seed = 0`, $\alpha = 0.05$, $H_0: \mu_{B - A} \le 0$; details in [results/ab.md](results/ab.md)):

| Metric | Mean A | Mean B | Mean Diff (B − A) | SD Diff | Effect Size (`mean/sd`) | One-sided `p` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `judge_score` | 2.3500 | 2.3500 | +0.0000 | 0.6489 | +0.0000 | 0.6274 |
| `cosine_sim` | 0.7903 | 0.7945 | +0.0042 | 0.0225 | +0.1854 | 0.2174 |

**Result:** Fail to reject $H_0$ on both `judge_score` ($p = 0.6274$) and `cosine_sim` ($p = 0.2174$); Version B's silent checklist did not significantly outperform Version A.

## 5. Artifacts & Results

- [evals.md](evals.md) — Concise evaluation report, failure-mode analysis, and 10/90 token audit
- [results/A.csv](results/A.csv) — Per-case results for Prompt Version A (20 rows)
- [results/B.csv](results/B.csv) — Per-case results for Prompt Version B (20 rows)
- [results/confusion.md](results/confusion.md) — Human vs. LLM judge and cosine threshold confusion matrices
- [results/ab.md](results/ab.md) — Paired permutation A/B test summary
- [results/noise-A.png](results/noise-A.png) — Character vs. word noise robustness curves (Version A)

## 6. Reproduction

### Prerequisites

- [`uv`](https://docs.astral.sh/uv/) with Python `>=3.10,<3.13` (inline script metadata installs `model2vec`, `rapidfuzz`, and `matplotlib` automatically; first run downloads `minishlab/potion-base-8M`).
- Authenticated `agy` CLI on `PATH` (or `%LOCALAPPDATA%\agy\bin\agy.exe` on Windows) with access to `gemini-4-hydrogen-low` and `gemini-4-neon-low`.

### Commands

```bash
# 1. Run the 20-case evaluation grid for Version A and Version B
uv run run_loop.py --version A
uv run run_loop.py --version B

# 2. Generate the noise robustness plot (results/noise-A.png)
uv run plot.py

# 3. Compute confusion matrices against results/human.csv (results/confusion.md & .png)
uv run confusion.py

# 4. Run the paired A/B permutation test (results/ab.md)
uv run ab_test.py
```

## 7. Limitations & Cost

- **Small sample:** Results rest on only **4 short psychology texts** (~84–86 words each), **1 noise seed** (`seed = 42`) per condition, and **10 human labels** from a single rater (no inter-annotator agreement check).
- **Tokens & USD cost:** Across all 40 loops (160 calls), runs used `1,710,136` input + `115,422` output = **`1,825,558` total tokens** (`890,061` in A; `935,497` in B). **USD cost is unavailable** because the `agy` CLI uses quota metering and does not return per-call `cost_usd` values (left blank in [results/A.csv](results/A.csv) and [results/B.csv](results/B.csv)).
