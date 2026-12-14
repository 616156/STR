from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from .data import MCQSample


VALID_ANSWERS = {"A", "B", "C", "D"}


@dataclass(frozen=True)
class JsonCheck:
    is_valid: bool
    error_type: str | None
    parsed: dict[str, Any] | None


def check_json_schema(text: str, max_reason_chars: int = 30) -> JsonCheck:
    stripped = text.strip()
    if "```" in text:
        return JsonCheck(False, "markdown_fence", None)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        err = "extra_text" if "Extra data" in str(exc) else "parse_error"
        return JsonCheck(False, err, None)

    if not isinstance(parsed, dict):
        return JsonCheck(False, "not_object", None)
    if set(parsed.keys()) != {"answer", "reason"}:
        return JsonCheck(False, "bad_keys", parsed)
    if parsed["answer"] not in VALID_ANSWERS:
        return JsonCheck(False, "bad_answer", parsed)
    if not isinstance(parsed["reason"], str):
        return JsonCheck(False, "bad_reason_type", parsed)
    if len(parsed["reason"]) > max_reason_chars:
        return JsonCheck(False, "reason_too_long", parsed)
    return JsonCheck(True, None, parsed)


ANSWER_PATTERNS = [
    re.compile(r'"answer"\s*:\s*"([ABCD])"', re.IGNORECASE),
    re.compile(r"\banswer\s*(?:is|:|=)?\s*([ABCD])\b", re.IGNORECASE),
    re.compile(r"答案\s*(?:是|为|:|：)?\s*([ABCD])", re.IGNORECASE),
    re.compile(r"选项\s*([ABCD])", re.IGNORECASE),
    re.compile(r"^\s*([ABCD])(?:[\.\):：、\s]|$)", re.IGNORECASE | re.MULTILINE),
]


def extract_answer(text: str) -> str | None:
    check = check_json_schema(text)
    if check.parsed and check.parsed.get("answer") in VALID_ANSWERS:
        return str(check.parsed["answer"])
    for pattern in ANSWER_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1).upper()
    return None


def score_output(sample: MCQSample, text: str) -> dict[str, Any]:
    json_check = check_json_schema(text)
    parsed_answer = extract_answer(text)
    return {
        "sample_id": sample.id,
        "format_valid": int(json_check.is_valid),
        "format_error": json_check.error_type,
        "parsed_answer": parsed_answer,
        "correct": int(parsed_answer == sample.answer) if parsed_answer is not None else 0,
        "gold_answer": sample.answer,
        "json_check": asdict(json_check),
    }


def failure_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        err = row.get("format_error") or "valid"
        counts[err] = counts.get(err, 0) + 1
    return counts


def retention_rate(base_rows: list[dict[str, Any]], rows: list[dict[str, Any]]) -> float:
    if len(base_rows) != len(rows):
        raise ValueError("base_rows and rows must have the same length")
    if not rows:
        return 0.0
    kept = 0
    for base, new in zip(base_rows, rows, strict=True):
        base_answer = base.get("parsed_answer")
        new_answer = new.get("parsed_answer")
        kept += int(base_answer is not None and new_answer is not None and base_answer == new_answer)
    return kept / len(rows)


def transition_table(base_rows: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, int]:
    table = {
        "correct_to_correct": 0,
        "correct_to_wrong": 0,
        "wrong_to_correct": 0,
        "wrong_to_wrong": 0,
        "unable_parse": 0,
    }
    for base, new in zip(base_rows, rows, strict=True):
        if base.get("parsed_answer") is None or new.get("parsed_answer") is None:
            table["unable_parse"] += 1
            continue
        b = bool(base.get("correct"))
        n = bool(new.get("correct"))
        if b and n:
            table["correct_to_correct"] += 1
        elif b and not n:
            table["correct_to_wrong"] += 1
        elif not b and n:
            table["wrong_to_correct"] += 1
        else:
            table["wrong_to_wrong"] += 1
    return table
