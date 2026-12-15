# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "model2vec",
#   "rapidfuzz",
# ]
# ///
"""String and Model2Vec embedding similarity metrics for translation evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from rapidfuzz.distance import Levenshtein

MODEL_NAME = "minishlab/potion-base-8M"
_MODEL: Any = None


def _get_model() -> Any:
    global _MODEL
    if _MODEL is None:
        from model2vec import StaticModel

        _MODEL = StaticModel.from_pretrained(MODEL_NAME)
    return _MODEL


def levenshtein_sim(a: str, b: str) -> float:
    """Return normalized Levenshtein similarity: 1 - distance / max(len(a), len(b))."""
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0
    dist = Levenshtein.distance(a, b)
    return 1.0 - (dist / max_len)


def cosine_sim(a: str, b: str) -> float:
    """Return cosine similarity using normalized Model2Vec embeddings (dot product)."""
    model = _get_model()
    emb = np.asarray(model.encode([a, b]), dtype=np.float64)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.where(norms == 0.0, 1.0, norms)
    return float(emb[0] @ emb[1])


def score_pair(a: str, b: str) -> dict[str, float]:
    """Compute levenshtein_sim, cosine_sim, and cosine_dist for two texts."""
    lev = levenshtein_sim(a, b)
    cos = cosine_sim(a, b)
    return {
        "levenshtein_sim": round(lev, 4),
        "cosine_sim": round(cos, 4),
        "cosine_dist": round(1.0 - cos, 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score similarity between two text files.")
    parser.add_argument("file_a", type=Path, help="First text file")
    parser.add_argument("file_b", type=Path, help="Second text file")
    args = parser.parse_args(argv)

    text_a = args.file_a.read_text(encoding="utf-8").strip()
    text_b = args.file_b.read_text(encoding="utf-8").strip()
    scores = score_pair(text_a, text_b)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(scores, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
