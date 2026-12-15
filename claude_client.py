"""Helpers for invoking Claude Code CLI (-p --output-format json) and parsing outputs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any


@dataclass
class ClaudeResponse:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    seconds: float


def call_claude(model: str, system_prompt: str, user_input: str) -> ClaudeResponse:
    """Run one non-interactive `claude -p` call with text on stdin and JSON output."""
    cmd = [
        "claude",
        "-p",
        "--model",
        model,
        "--system-prompt",
        system_prompt,
        "--output-format",
        "json",
        "--no-session-persistence",
        "--tools",
        "",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        input=user_input,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    elapsed = round(time.perf_counter() - t0, 3)

    stdout = proc.stdout.strip()
    if not stdout:
        err = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"claude -p failed ({model}): {err}")

    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Non-JSON response from claude ({model}): {stdout[:300]}") from exc

    if payload.get("is_error") or proc.returncode != 0:
        msg = payload.get("result") or proc.stderr.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"claude -p error ({model}): {msg}")

    usage = payload.get("usage") or {}
    in_tokens = (
        int(usage.get("input_tokens") or 0)
        + int(usage.get("cache_creation_input_tokens") or 0)
        + int(usage.get("cache_read_input_tokens") or 0)
    )
    out_tokens = int(usage.get("output_tokens") or 0)
    cost = float(payload.get("total_cost_usd") or 0.0)
    return ClaudeResponse(
        text=str(payload.get("result", "")).strip(),
        input_tokens=in_tokens,
        output_tokens=out_tokens,
        cost_usd=cost,
        seconds=elapsed,
    )


def run_judge_tools(orig_path: Path, final_text: str) -> dict[str, float]:
    """Compute metrics via `uv run judge_tools.py ORIGINAL_FILE FINAL_FILE`."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", encoding="utf-8", delete=False
    ) as tmp:
        tmp.write(final_text)
        tmp_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            ["uv", "run", "judge_tools.py", str(orig_path), str(tmp_path)],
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
