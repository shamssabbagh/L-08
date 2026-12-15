"""Inject character-level or word-level noise into text for robustness testing."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import re
import sys

QWERTY_NEIGHBORS: dict[str, str] = {
    "q": "wa", "w": "qeas", "e": "wrsd", "r": "etdf", "t": "ryfg",
    "y": "tugh", "u": "yihj", "i": "uojk", "o": "ipkl", "p": "ol",
    "a": "qwsz", "s": "awedxz", "d": "serfcx", "f": "drtgvc", "g": "ftyhbv",
    "h": "gyujnb", "j": "huikmn", "k": "jiolm", "l": "kop",
    "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn",
    "n": "bhjm", "m": "njk",
}

UNRELATED_WORDS: tuple[str, ...] = (
    "banana", "spaceship", "violin", "umbrella", "penguin", "toaster",
    "volcano", "backpack", "giraffe", "cactus", "submarine", "pancake",
    "telescope", "hammock", "pretzel", "kangaroo", "lantern", "accordion",
    "pineapple", "lighthouse", "parachute", "boomerang", "cupcake", "flamingo",
    "windmill", "compass", "watermelon", "trampoline", "saxophone", "snowflake",
    "avocado", "chandelier", "helicopter", "marshmallow", "carousel", "porcupine",
    "teacup", "escalator", "blueberry", "suitcase",
)

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def _match_case(template: str, replacement: str) -> str:
    if template.isupper() and len(template) > 1:
        return replacement.upper()
    if template[0].isupper():
        return replacement.capitalize()
    return replacement


def _validate_level(level: float) -> None:
    if not 0.0 <= level <= 1.0:
        raise ValueError(f"level must be between 0.0 and 1.0, got {level}")


def char_noise(text: str, level: float, seed: int) -> str:
    """Perturb a fraction `level` of letters via replace, delete, or swap."""
    _validate_level(level)
    rng = random.Random(seed)
    chars = list(text)
    letter_indices = [i for i, ch in enumerate(chars) if ch.isalpha()]
    count = min(len(letter_indices), round(len(letter_indices) * level))
    chosen = set(rng.sample(letter_indices, count))

    out: list[str] = []
    i = 0
    while i < len(chars):
        if i not in chosen:
            out.append(chars[i])
            i += 1
            continue

        ops = ["replace", "delete"]
        if i + 1 < len(chars) and chars[i + 1].isalpha():
            ops.append("swap")
        op = rng.choice(ops)

        if op == "replace":
            ch = chars[i]
            neighbors = QWERTY_NEIGHBORS.get(ch.lower(), "etaoinshrdlu")
            rep = rng.choice(neighbors)
            out.append(rep.upper() if ch.isupper() else rep)
            i += 1
        elif op == "delete":
            i += 1
        else:
            out.append(chars[i + 1])
            out.append(chars[i])
            i += 2

    return "".join(out)


def word_noise(text: str, level: float, seed: int) -> str:
    """Replace a fraction `level` of words with unrelated English words."""
    _validate_level(level)
    rng = random.Random(seed)
    matches = list(WORD_RE.finditer(text))
    count = min(len(matches), round(len(matches) * level))
    chosen = set(rng.sample(range(len(matches)), count))

    out: list[str] = []
    pos = 0
    for idx, match in enumerate(matches):
        out.append(text[pos : match.start()])
        if idx in chosen:
            word = rng.choice(UNRELATED_WORDS)
            out.append(_match_case(match.group(0), word))
        else:
            out.append(match.group(0))
        pos = match.end()
    out.append(text[pos:])
    return "".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inject character or word noise into text.")
    parser.add_argument("file", type=Path, help="Input text file")
    parser.add_argument("--type", dest="noise_type", choices=["char", "word"], required=True)
    parser.add_argument("--level", type=float, default=0.2, help="Noise fraction in [0, 1]")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args(argv)

    text = args.file.read_text(encoding="utf-8")
    fn = char_noise if args.noise_type == "char" else word_noise
    result = fn(text, args.level, args.seed)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(result)
    if not result.endswith("\n"):
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
