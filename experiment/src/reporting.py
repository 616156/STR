from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def write_json(path: str | Path, data: Any) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def scatter_svg(path: str | Path, rows: list[dict[str, Any]], selection: dict[str, Any], tau: float, epsilon: float) -> None:
    width, height = 760, 480
    margin = 64
    xs = [float(r["delta_json"]) for r in rows] or [0.0]
    ys = [float(r["delta_accuracy"]) for r in rows] or [0.0]
    xmin = min(min(xs), -0.05)
    xmax = max(max(xs), tau + 0.05)
    ymin = min(min(ys), -epsilon - 0.08)
    ymax = max(max(ys), epsilon + 0.08)
    if xmax == xmin:
        xmax += 1.0
    if ymax == ymin:
        ymax += 1.0

    def px(x: float) -> float:
        return margin + (x - xmin) / (xmax - xmin) * (width - 2 * margin)

    def py(y: float) -> float:
        return height - margin - (y - ymin) / (ymax - ymin) * (height - 2 * margin)

    target_key = selection.get("target", {}).get("scan_key")
    selective_key = selection.get("selective", {}).get("scan_key")
    random_key = selection.get("random", {}).get("scan_key")

    points = []
    for row in rows:
        key = row.get("scan_key")
        color = "#444"
        radius = 4
        label = ""
        if key == target_key:
            color = "#d62728"
            radius = 7
            label = "target"
        elif key == selective_key:
            color = "#2ca02c"
            radius = 7
            label = "selective"
        elif key == random_key:
            color = "#1f77b4"
            radius = 7
            label = "random"
        elif row.get("candidate_type") == "random":
            color = "#6baed6"
        elif row.get("candidate_type") == "high_activation_low_diff":
            color = "#9467bd"
        points.append(
            f'<circle cx="{px(float(row["delta_json"])):.1f}" cy="{py(float(row["delta_accuracy"])):.1f}" '
            f'r="{radius}" fill="{color}"><title>{label or key}</title></circle>'
        )

    tau_x = px(tau)
    eps_y1 = py(epsilon)
    eps_y2 = py(-epsilon)
    zero_x = px(0.0)
    zero_y = py(0.0)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <rect x="{tau_x:.1f}" y="{eps_y1:.1f}" width="{width - margin - tau_x:.1f}" height="{eps_y2 - eps_y1:.1f}" fill="#dff3df" opacity="0.75"/>
  <line x1="{margin}" y1="{zero_y:.1f}" x2="{width - margin}" y2="{zero_y:.1f}" stroke="#bbbbbb"/>
  <line x1="{zero_x:.1f}" y1="{margin}" x2="{zero_x:.1f}" y2="{height - margin}" stroke="#bbbbbb"/>
  <line x1="{tau_x:.1f}" y1="{margin}" x2="{tau_x:.1f}" y2="{height - margin}" stroke="#4daf4a" stroke-dasharray="6 4"/>
  <line x1="{margin}" y1="{eps_y1:.1f}" x2="{width - margin}" y2="{eps_y1:.1f}" stroke="#4daf4a" stroke-dasharray="6 4"/>
  <line x1="{margin}" y1="{eps_y2:.1f}" x2="{width - margin}" y2="{eps_y2:.1f}" stroke="#4daf4a" stroke-dasharray="6 4"/>
  <rect x="{margin}" y="{margin}" width="{width - 2 * margin}" height="{height - 2 * margin}" fill="none" stroke="#333"/>
  {''.join(points)}
  <text x="{width / 2}" y="{height - 18}" text-anchor="middle" font-family="sans-serif" font-size="14">Delta JSON success</text>
  <text x="20" y="{height / 2}" transform="rotate(-90 20 {height / 2})" text-anchor="middle" font-family="sans-serif" font-size="14">Delta accuracy</text>
  <text x="{margin}" y="34" font-family="sans-serif" font-size="16" font-weight="700">Experiment A validation scan</text>
  <text x="{width - margin}" y="34" text-anchor="end" font-family="sans-serif" font-size="12">green area: JSON gain >= tau and |accuracy delta| <= epsilon</text>
</svg>
'''
    Path(path).write_text(svg, encoding="utf-8")


def markdown_report(
    path: str | Path,
    *,
    run_id: str,
    summary_rows: list[dict[str, Any]],
    selection: dict[str, Any],
    decision: dict[str, Any],
    example: dict[str, Any] | None,
) -> None:
    lines = [
        "# NeuroSep Experiment A Pilot Report",
        "",
        f"- run_id: `{run_id}`",
        f"- decision: `{decision['label']}`",
        f"- decision_reason: {decision['reason']}",
        "",
        "## Summary",
        "",
        "| method | split | JSON | accuracy | retention | delta JSON | delta accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            "| {method} | {split} | {json_success_rate:.3f} | {accuracy:.3f} | {retention:.3f} | {delta_json:.3f} | {delta_accuracy:.3f} |".format(
                **row
            )
        )
    lines.extend(["", "## Selection", "", "```json", json.dumps(selection, ensure_ascii=False, indent=2), "```"])
    if example:
        lines.extend(["", "## Fixed-Seed Example", "", "```json", json.dumps(example, ensure_ascii=False, indent=2), "```"])
    else:
        lines.extend(["", "## Fixed-Seed Example", "", "No case matched the strict showcase pattern in this tiny pilot."])
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
