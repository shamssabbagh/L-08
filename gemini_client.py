"""Helpers for invoking Gemini via the authenticated `agy` CLI and scoring via judge_tools.py."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any

TRANSLATOR_MODEL = "gemini-4-hydrogen-low"
JUDGE_MODEL = "gemini-4-neon-low"
_ISOLATED_CWD = Path(tempfile.gettempdir()) / "agy_isolated_eval"


@dataclass
class GeminiResponse:
    text: str
    model: str
    conversation_id: str
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    seconds: float


def _find_agy() -> str:
    found = shutil.which("agy")
    if found:
        return found
    candidate = Path.home() / "AppData" / "Local" / "agy" / "bin" / "agy.exe"
    if candidate.is_file():
        return str(candidate)
    raise RuntimeError("agy CLI not found on PATH or in AppData\\Local\\agy\\bin\\agy.exe")


def call_gemini(model: str, system_prompt: str, user_input: str, retries: int = 2) -> GeminiResponse:
    """Run one isolated non-interactive `agy -p` call with a fresh conversation context."""
    agy = _find_agy()
    _ISOLATED_CWD.mkdir(parents=True, exist_ok=True)
    full_prompt = (
        f"SYSTEM INSTRUCTIONS:\n{system_prompt}\n\n"
        "IMPORTANT: Do not use any tools or read any files. Follow the instructions above strictly.\n\n"
        f"INPUT:\n{user_input}"
    )
    cmd = [
        agy,
        "--model",
        model,
        "--output-format",
        "json",
        "--disable-slash-commands",
        f"-p={full_prompt}",
    ]
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=str(_ISOLATED_CWD),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        elapsed = round(time.perf_counter() - t0, 3)
        stdout = proc.stdout.strip()
        try:
            if not stdout:
                raise RuntimeError(proc.stderr.strip() or f"exit code {proc.returncode}")
            payload = json.loads(stdout)
            if proc.returncode != 0 or payload.get("status") != "SUCCESS":
                raise RuntimeError(payload.get("error") or payload.get("status") or stdout[:300])
            usage = payload.get("usage") or {}
            in_tok = int(usage["input_tokens"]) if "input_tokens" in usage else None
            out_tok = int(usage["output_tokens"]) if "output_tokens" in usage else None
            cost = float(payload["cost_usd"]) if "cost_usd" in payload else None
            return GeminiResponse(
                text=str(payload.get("response", "")).strip(),
                model=model,
                conversation_id=str(payload.get("conversation_id", "")),
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=cost,
                seconds=elapsed,
            )
        except Exception as exc:
            last_err = RuntimeError(f"agy call failed ({model}, attempt {attempt + 1}): {exc}")
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
    raise last_err  # type: ignore[misc]


def run_judge_tools(orig_path: Path, final_text: str) -> dict[str, float]:
    """Compute Model2Vec cosine + Levenshtein metrics via `uv run judge_tools.py`."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", encoding="utf-8", delete=False) as tmp:
        tmp.write(final_text)
        tmp_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            ["uv", "run", "judge_tools.py", str(orig_path.resolve()), str(tmp_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"judge_tools.py failed: {proc.stderr.strip() or proc.stdout.strip()}")
        return json.loads(proc.stdout)
    finally:
        tmp_path.unlink(missing_ok=True)


def parse_judge_json(raw: str) -> dict[str, Any]:
    """Extract the JSON object returned by the judge model."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise RuntimeError(f"Judge did not return JSON: {raw[:300]}")
        return json.loads(match.group(0))
