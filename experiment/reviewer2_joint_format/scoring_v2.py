"""Development-calibrated v2 joint JSON-format / GSM8K answer scoring.

The original scoring.py remains immutable; v2 broadens only explicit-final-answer
coverage, using development outputs and generic fixtures before test generation.

No last-number fallback. Unknown answers remain in the evaluation denominator.
Numerical extraction is independent of JSON-format validity.
"""
from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

SCORING_VERSION = "joint-format-v2-dev-calibrated"
NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
FORMAT_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")
NUMERIC = re.compile(rf"(?:{NUMBER})(?:\s*/\s*(?:{NUMBER}))?\Z")
NUMBER_PREFIX = re.compile(rf"(?:{NUMBER})(?:\s*/\s*(?:{NUMBER}))?")


def numeric_fraction(value: Any) -> Fraction:
    """Parse a finite numeric value without rounding or unit removal."""
    if isinstance(value, bool) or value is None:
        raise ValueError("not_numeric")
    if isinstance(value, (int, float, Decimal)):
        text = str(value)
    elif isinstance(value, str):
        text = value.strip().replace("−", "-")
    else:
        raise ValueError("not_numeric")
    if not NUMERIC.fullmatch(text):
        raise ValueError("not_numeric")
    try:
        parts = text.replace(",", "").split("/")
        out = Fraction(Decimal(parts[0].strip()))
        if len(parts) == 2:
            out /= Fraction(Decimal(parts[1].strip()))
        return out
    except (InvalidOperation, ZeroDivisionError, ValueError, OverflowError) as exc:
        raise ValueError("not_finite_numeric") from exc


def canonical_numeric(value: Any) -> str:
    value = numeric_fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    # Exact rational representation prevents decimal-rounding disagreements.
    return f"{value.numerator}/{value.denominator}"


def _strict_json(response: str) -> tuple[bool, str, Any]:
    duplicate = []

    def pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                duplicate.append(key)
            obj[key] = value
        return obj

    def reject_constant(value):
        raise ValueError(value)

    try:
        obj = json.loads(response, object_pairs_hook=pairs,
                         parse_float=Decimal, parse_constant=reject_constant)
    except (ValueError, json.JSONDecodeError):
        return False, "not_whole_strict_json", None
    if duplicate:
        return False, "duplicate_keys", obj
    if not isinstance(obj, dict):
        return False, "not_object", obj
    if set(obj) != {"solution", "answer"}:
        return False, "wrong_keys", obj
    if not isinstance(obj["solution"], str) or not obj["solution"].strip():
        return False, "empty_or_nonstring_solution", obj
    try:
        numeric_fraction(obj["answer"])
        if isinstance(obj["answer"], str) and not FORMAT_NUMBER.fullmatch(obj["answer"].strip()):
            raise ValueError("format_answer_not_decimal")
    except ValueError:
        return False, "answer_not_finite_numeric", obj
    return True, "ok", obj


def _unformat(text: str) -> str:
    text = text.strip().replace("−", "-")
    text = text.replace("\\,", "").replace("\\$", "$")
    text = re.sub(r"\\(?:d?frac)\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", text)
    text = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r" \1 ", text)
    text = re.sub(r"\\[()[\]]", "", text)
    return text.strip(" \t*$`:=")


def _explicit_number(text: str) -> tuple[str | None, str | None]:
    """One distinct numeric value inside an explicitly delimited answer span.

    A subject, verb, unit, currency or Markdown may surround the value. Every
    numeric mention is considered; no use of gold, question text, or token order
    selects among different values. Unit conversions therefore remain unknown.
    """
    text = _unformat(text)
    if re.search(r"[/=]\s*$", text):
        return None, "incomplete_explicit_expression"
    matches = list(NUMBER_PREFIX.finditer(text))
    if not matches:
        return None, "explicit_marker_without_numeric_value"
    values = set()
    for match in matches:
        try:
            values.add(canonical_numeric(match.group()))
        except ValueError:
            return None, "invalid_explicit_numeric_value"
    if len(values) != 1:
        return None, "multiple_distinct_values_in_explicit_answer"
    if re.search(r"\bnot\s+(?:\*|\$|`)*[+-]?[\d.]", text, re.I):
        return None, "explicit_numeric_negation"
    return next(iter(values)), None


def score_response(response: str | None, gold: Any, *, truncated: bool = False) -> dict:
    """Return independent format/math judgments plus auditable parse evidence.

    math_correct=None means unknown (fixed denominator, no success credit).
    Empty output is a known failure. A truncated output can still receive math
    credit when its final answer is complete and unambiguous.
    """
    if isinstance(gold, dict):
        gold = gold["gold_numeric"]
    gold_value = canonical_numeric(gold)
    text = "" if response is None else str(response)
    clean = text.strip()
    format_ok, format_reason, obj = _strict_json(clean)
    candidates = []
    ambiguities = []

    def add(route: str, raw: Any, start: int, *, explicit=False):
        if explicit:
            value, error = _explicit_number(str(raw))
        else:
            try:
                value, error = canonical_numeric(raw), None
            except ValueError:
                value, error = _explicit_number(raw) if isinstance(raw, str) else (None, "invalid_answer_field")
        item = {"route": route, "raw": str(raw), "value": value, "start": start}
        if error:
            item["error"] = error
            ambiguities.append(error)
        candidates.append(item)

    # Scan complete answer-field values even inside invalid/wrapped JSON. Escaped
    # quote characters inside solution strings are not interpreted as keys.
    fields = list(re.finditer(r'''(?<!\\)(?:"answer"|'answer')\s*:\s*''', clean))
    for match in fields:
        tail = clean[match.end():]
        if tail.startswith('"'):
            try:
                value, _ = json.JSONDecoder().raw_decode(tail)
                add("answer_field", value, match.start())
            except (ValueError, json.JSONDecodeError):
                ambiguities.append("incomplete_answer_field")
        elif tail.startswith("'"):
            quoted = re.match(r"'([^'\n]*)'", tail)
            if quoted:
                add("answer_field_nonjson_quotes", quoted.group(1), match.start())
            else:
                ambiguities.append("incomplete_answer_field")
        else:
            number = NUMBER_PREFIX.match(tail)
            if number and (re.match(r"\s*[,}\]\n]", tail[number.end():]) or
                           (not truncated and not tail[number.end():].strip())):
                add("answer_field", number.group(), match.start())
            else:
                ambiguities.append("invalid_or_incomplete_answer_field")

    # A strict JSON decoder also recognizes escaped key spellings (e.g.
    # ans\\u0077er). Include the decoded value independently of the lexical
    # scan; the scan retains duplicate-key conflict evidence when present.
    if isinstance(obj, dict) and "answer" in obj:
        add("decoded_json_answer", obj["answer"], 0)

    # Decode the solution string for explicit, potentially conflicting claims;
    # ordinary intermediate arithmetic is deliberately ignored.
    prose = obj.get("solution", "") if isinstance(obj, dict) else clean
    if not isinstance(prose, str):
        prose = ""
    for match in re.finditer(r"####\s*([^\n\r]+)", prose):
        add("hash_final", match.group(1), match.start(), explicit=True)
    # One nesting level covers ordinary values and \frac{numerator}{denominator}.
    for match in re.finditer(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", prose):
        add("boxed", match.group(1), match.start(), explicit=True)
    marker = re.compile(
        r"\b(?:final\s+(?:numerical\s+)?answer(?:\s+is)?|"
        r"the\s+answer\s+is|answer\s*:)[ \t]*[:=]?[ \t]*", re.I)
    for match in marker.finditer(prose):
        # Accept a marked answer paragraph even when a Markdown heading and
        # the sentence are separated by line breaks. Stop at the next blank
        # paragraph; additional explicit answer markers are checked separately.
        tail = prose[match.end():].lstrip(" \t\r\n*`:_")
        block = re.split(r"\n\s*\n", tail, maxsplit=1)[0]
        if "\\boxed{" in block or (fields and block.lstrip().startswith("{")):
            continue
        add("explicit_final_paragraph", block, match.start(), explicit=True)
    # Weaker conclusion cues are used only when no stronger explicit marker or
    # answer field is present, and only on the final prose line.
    if not candidates and not ambiguities:
        for match in re.finditer(r"\b(?:therefore|thus|hence|so)[,:]?\s+([^\n\r]+)", prose, re.I):
            if not prose[match.end():].strip():
                add("terminal_conclusion", match.group(1), match.start(), explicit=True)

    # A whole response, or the final standalone line, consisting only of a
    # number (optional currency/markdown) is an explicit answer, not a last
    # numeric token taken from arbitrary reasoning.
    if not isinstance(obj, dict) and not fields and clean:
        last_line = clean.splitlines()[-1].strip()
        bare = _unformat(last_line).rstrip(".")
        try:
            value = canonical_numeric(bare)
            add("standalone_numeric", value, clean.rfind(last_line))
        except ValueError:
            # An entire final line beginning with a number plus units is also
            # an explicit answer. Equations / multiple distinct values remain
            # unknown; arbitrary prose ending in a number is never used.
            if NUMBER_PREFIX.match(bare):
                add("standalone_numeric_with_units", bare, clean.rfind(last_line), explicit=True)
            elif re.fullmatch(r"\*\*[^\n]+\*\*", last_line) and not candidates and not ambiguities:
                add("terminal_bold_answer", last_line, clean.rfind(last_line), explicit=True)

    unique = sorted({r["value"] for r in candidates if r["value"] is not None})
    empty = not clean
    if empty:
        correct, unknown, value, reason = False, False, None, "empty_response"
    elif ambiguities:
        correct, unknown, value, reason = None, True, None, ";".join(sorted(set(ambiguities)))
    elif len(unique) > 1:
        correct, unknown, value, reason = None, True, None, "conflicting_explicit_answers"
    elif not unique:
        correct, unknown, value, reason = None, True, None, "no_explicit_numeric_answer"
    else:
        value = unique[0]
        correct, unknown, reason = value == gold_value, False, "numeric_match" if value == gold_value else "numeric_mismatch"
    routes = sorted({r["route"] for r in candidates})
    return {"scoring_version": SCORING_VERSION, "format_ok": format_ok,
            "math_correct": correct, "math_unknown": unknown,
            "joint_ok": bool(format_ok and correct is True), "math_value": value,
            "gold_numeric": gold_value, "parse_route": "+".join(routes) or "none",
            "format_reason": format_reason, "math_reason": reason,
            "empty": empty, "truncated": bool(truncated),
            "answer_candidates": candidates}
