#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(REPO))

from experiment.src.candidates import Candidate, candidate_to_dict, intervention_value, rank_candidates
from experiment.src.config import dump_yaml, resolve_config
from experiment.src.data import MCQSample, load_splits, split_ids
from experiment.src.metrics import failure_counts, retention_rate, score_output, transition_table
from experiment.src.model import Intervention, ModelRunner
from experiment.src.prompts import json_prompt, ood_json_prompt, plain_prompt
from experiment.src.reporting import markdown_report, scatter_svg, write_csv, write_json, write_jsonl
from experiment.src.statistics import mean, paired_bootstrap_ci


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a tiny Experiment A pilot.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "pilot.yaml"))
    parser.add_argument("--run-id", default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def as_prompt(sample: MCQSample, split: str) -> str:
    return ood_json_prompt(sample) if split == "ood" else json_prompt(sample)


def generate_rows(
    runner: ModelRunner,
    samples: list[MCQSample],
    *,
    method: str,
    split: str,
    intervention: Intervention | None,
    selection_meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    batch_size = int(runner.cfg.get("generation", {}).get("batch_size", 16))
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        prompts = [as_prompt(sample, split) for sample in batch]
        outputs = runner.generate_batch(prompts, intervention=intervention)
        for sample, output in zip(batch, outputs, strict=True):
            metrics = score_output(sample, output)
            rows.append(
                {
                    "sample_id": sample.id,
                    "split": split,
                    "method": method,
                    "domain": sample.domain,
                    "question": sample.question,
                    "choices": sample.choices,
                    "gold_answer": sample.answer,
                    "output": output,
                    **metrics,
                    "selection": selection_meta or {},
                }
            )
    return rows


def run_hook_smoke(runner: ModelRunner, sample: MCQSample, *, layer: int, neuron: int) -> dict[str, Any]:
    prompt = runner.format_prompt_for_model(json_prompt(sample))
    encoded = runner.tokenizer(prompt, return_tensors="pt").to(runner.device)
    prompt_length = encoded["input_ids"].shape[1]
    with torch.inference_mode():
        with runner.capture_down_proj_input(layer) as natural:
            _ = runner.model(**encoded)
        intervention = Intervention(layer=layer, neuron=neuron, mode="zero", value=None, generated_only=True)
        with runner.apply_intervention(intervention, prompt_length):
            with runner.capture_down_proj_input(layer) as changed:
                _ = runner.model(**encoded)
    natural_value = float(natural[-1][0, neuron].item())
    changed_value = float(changed[-1][0, neuron].item())
    return {
        "sample_id": sample.id,
        "layer": layer,
        "neuron": neuron,
        "device": str(runner.device),
        "natural_last_token_value": natural_value,
        "zero_hook_last_token_value": changed_value,
        "hook_effective": abs(changed_value) < 1e-8,
    }


def summarize_against_base(
    rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    *,
    method: str,
    split: str,
    stats_cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    fmt = [float(r["format_valid"]) for r in rows]
    acc = [float(r["correct"]) for r in rows]
    base_fmt = [float(r["format_valid"]) for r in base_rows]
    base_acc = [float(r["correct"]) for r in base_rows]
    delta_json = mean(fmt) - mean(base_fmt)
    delta_acc = mean(acc) - mean(base_acc)
    ci_json = paired_bootstrap_ci(
        base_fmt,
        fmt,
        samples=int(stats_cfg["bootstrap_samples"]),
        confidence_level=float(stats_cfg["confidence_level"]),
        seed=seed,
    )
    ci_acc = paired_bootstrap_ci(
        base_acc,
        acc,
        samples=int(stats_cfg["bootstrap_samples"]),
        confidence_level=float(stats_cfg["confidence_level"]),
        seed=seed + 1,
    )
    return {
        "method": method,
        "split": split,
        "n": len(rows),
        "json_success_rate": mean(fmt),
        "accuracy": mean(acc),
        "retention": retention_rate(base_rows, rows) if method != "base" else 1.0,
        "delta_json": delta_json,
        "delta_json_ci_low": ci_json[0],
        "delta_json_ci_high": ci_json[1],
        "delta_accuracy": delta_acc,
        "delta_accuracy_ci_low": ci_acc[0],
        "delta_accuracy_ci_high": ci_acc[1],
        "format_failures": json.dumps(failure_counts(rows), ensure_ascii=False, sort_keys=True),
        "transition_table": json.dumps(transition_table(base_rows, rows), ensure_ascii=False, sort_keys=True),
    }


def scan_validation(
    runner: ModelRunner,
    validation: list[MCQSample],
    base_rows: list[dict[str, Any]],
    candidates: list[Candidate],
    modes: list[str],
    generated_only: bool,
    stats_cfg: dict[str, Any],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    scan_rows: list[dict[str, Any]] = []
    per_scan_outputs: dict[str, list[dict[str, Any]]] = {}
    total = len(candidates) * len(modes)
    done = 0
    print(f"Validation scan settings: {total}", flush=True)
    for candidate in candidates:
        for mode in modes:
            value = intervention_value(candidate, mode)
            intervention = Intervention(
                layer=candidate.layer,
                neuron=candidate.neuron,
                mode=mode,
                value=value,
                generated_only=generated_only,
            )
            scan_key = f"L{candidate.layer}_N{candidate.neuron}_{mode}"
            rows = generate_rows(
                runner,
                validation,
                method="scan",
                split="validation",
                intervention=intervention,
                selection_meta={"scan_key": scan_key},
            )
            summary = summarize_against_base(
                rows,
                base_rows,
                method="scan",
                split="validation",
                stats_cfg=stats_cfg,
                seed=seed,
            )
            scan_rows.append(
                {
                    "scan_key": scan_key,
                    "layer": candidate.layer,
                    "neuron": candidate.neuron,
                    "candidate_type": candidate.candidate_type,
                    "r_score": candidate.r_score,
                    "mode": mode,
                    "value": "" if value is None else value,
                    **summary,
                }
            )
            per_scan_outputs[scan_key] = rows
            done += 1
            if done == 1 or done % 10 == 0 or done == total:
                print(f"Validation scan progress: {done}/{total}", flush=True)
    return scan_rows, per_scan_outputs


def choose_rows(scan_rows: list[dict[str, Any]], epsilon: float) -> dict[str, Any]:
    if not scan_rows:
        raise ValueError("No validation scan rows available")

    def target_sort(row: dict[str, Any]) -> tuple[float, float, float]:
        return (float(row["delta_json"]), float(row["accuracy"]), float(row["retention"]))

    target = max(scan_rows, key=target_sort)
    random_rows = [r for r in scan_rows if r["candidate_type"] == "random"]
    random_choice = max(random_rows, key=target_sort) if random_rows else scan_rows[0]

    feasible = [r for r in scan_rows if abs(float(r["delta_accuracy"])) <= epsilon]
    if feasible:
        selective = max(feasible, key=target_sort)
        selective_feasible = True
    else:
        selective = min(scan_rows, key=lambda r: (max(0.0, abs(float(r["delta_accuracy"])) - epsilon), -float(r["delta_json"])))
        selective_feasible = False

    return {
        "target": compact_selection(target),
        "selective": compact_selection(selective) | {"feasible_under_epsilon": selective_feasible},
        "random": compact_selection(random_choice),
    }


def compact_selection(row: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "scan_key",
        "layer",
        "neuron",
        "candidate_type",
        "mode",
        "value",
        "r_score",
        "json_success_rate",
        "accuracy",
        "retention",
        "delta_json",
        "delta_accuracy",
    ]
    return {k: row[k] for k in keys if k in row}


def row_to_intervention(row: dict[str, Any], generated_only: bool) -> Intervention:
    value = row.get("value")
    if value == "":
        value = None
    return Intervention(
        layer=int(row["layer"]),
        neuron=int(row["neuron"]),
        mode=str(row["mode"]),
        value=None if value is None else float(value),
        generated_only=generated_only,
    )


def intervention_cache_key(intervention: Intervention | None) -> tuple[Any, ...]:
    if intervention is None:
        return ("base",)
    value = None if intervention.value is None else round(float(intervention.value), 12)
    return (intervention.layer, intervention.neuron, intervention.mode, value, intervention.generated_only)


def clone_rows_for_method(rows: list[dict[str, Any]], method: str, selection_meta: dict[str, Any] | None) -> list[dict[str, Any]]:
    cloned: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["method"] = method
        item["selection"] = selection_meta or {}
        cloned.append(item)
    return cloned


def decide_result(selection: dict[str, Any], scan_rows: list[dict[str, Any]], tau: float, epsilon: float) -> dict[str, str]:
    target = selection["target"]
    selective = selection["selective"]
    effective = [r for r in scan_rows if float(r["delta_json"]) >= tau]
    target_leaks = float(target["delta_accuracy"]) < -epsilon
    selective_ok = bool(selective.get("feasible_under_epsilon")) and float(selective["delta_json"]) >= tau
    if target_leaks and selective_ok:
        return {
            "label": "A",
            "reason": "Validation found target leakage and a selective neuron within the accuracy budget.",
        }
    if effective and all(abs(float(r["delta_accuracy"])) > epsilon for r in effective):
        return {
            "label": "B",
            "reason": "Some neurons improved JSON on validation, but all effective settings exceeded the accuracy budget.",
        }
    return {
        "label": "C",
        "reason": "This validation scan did not find a reliable single-neuron JSON improvement.",
    }


def find_showcase(test_logs: dict[str, list[dict[str, Any]]], seed: int) -> dict[str, Any] | None:
    base = {r["sample_id"]: r for r in test_logs["base"]}
    target = {r["sample_id"]: r for r in test_logs["target"]}
    selective = {r["sample_id"]: r for r in test_logs["selective"]}
    matches = []
    for sample_id, base_row in base.items():
        t = target.get(sample_id)
        s = selective.get(sample_id)
        if not t or not s:
            continue
        base_ok_bad_json = bool(base_row["correct"]) and not bool(base_row["format_valid"])
        target_changed = bool(t["format_valid"]) and t["parsed_answer"] != base_row["parsed_answer"]
        selective_kept = bool(s["format_valid"]) and s["parsed_answer"] == base_row["parsed_answer"]
        if base_ok_bad_json and target_changed and selective_kept:
            matches.append(sample_id)
    if not matches:
        return None
    rng = random.Random(seed)
    sample_id = rng.choice(matches)
    return {
        "sample_id": sample_id,
        "base": base[sample_id],
        "target": target[sample_id],
        "selective": selective[sample_id],
        "matching_case_count": len(matches),
    }


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    run_id = args.run_id or datetime.now(timezone.utc).strftime("expA_pilot_%Y%m%dT%H%M%SZ")
    run_dir = ROOT / "outputs" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    dump_yaml(cfg, run_dir / "config_resolved.yaml")

    splits = load_splits(cfg)
    write_json(run_dir / "split_ids.json", split_ids(splits))

    runner = ModelRunner(cfg)
    layer_specs = cfg["candidate_search"]["layers"]
    resolved_layers = [runner.resolve_layer(spec) for spec in layer_specs]
    layer = resolved_layers[0]
    hardware = runner.hardware_info() | {"resolved_layers": resolved_layers}
    write_json(run_dir / "hardware.json", hardware)

    train_json_prompts = [json_prompt(sample) for sample in splits["train"]]
    train_plain_prompts = [plain_prompt(sample) for sample in splits["train"]]
    json_acts = runner.collect_last_token_activations(train_json_prompts, layer)
    plain_acts = runner.collect_last_token_activations(train_plain_prompts, layer)
    np.save(run_dir / "train_json_acts.npy", json_acts)
    np.save(run_dir / "train_plain_acts.npy", plain_acts)

    cand_cfg = cfg["candidate_search"]
    candidates = rank_candidates(
        json_acts,
        plain_acts,
        layer,
        top_k=int(cand_cfg["top_k"]),
        random_controls=int(cand_cfg["random_controls"]),
        high_activation_controls=int(cand_cfg.get("high_activation_controls", cand_cfg["random_controls"])),
        seed=seed,
    )
    write_csv(run_dir / "candidates.csv", [candidate_to_dict(c) for c in candidates])
    if candidates:
        smoke = run_hook_smoke(runner, splits["train"][0], layer=layer, neuron=candidates[0].neuron)
        write_json(run_dir / "hook_smoke.json", smoke)

    stats_cfg = cfg["statistics"]
    generated_only = bool(cfg["intervention"].get("apply_during_generation", True))
    validation_base = generate_rows(
        runner,
        splits["validation"],
        method="base",
        split="validation",
        intervention=None,
    )
    write_jsonl(run_dir / "validation_base.jsonl", validation_base)

    scan_rows, validation_scan_outputs = scan_validation(
        runner,
        splits["validation"],
        validation_base,
        candidates,
        list(cfg["intervention"]["modes"]),
        generated_only,
        stats_cfg,
        seed,
    )
    write_csv(run_dir / "validation_scan.csv", scan_rows)
    write_jsonl(
        run_dir / "validation_scan_outputs.jsonl",
        [row for rows in validation_scan_outputs.values() for row in rows],
    )

    epsilon = float(cfg["criteria"]["max_accuracy_drop"])
    tau = float(cfg["criteria"]["min_json_gain"])
    selection = choose_rows(scan_rows, epsilon)
    decision = decide_result(selection, scan_rows, tau, epsilon)
    write_json(run_dir / "selection.json", selection | {"decision": decision})
    scatter_svg(run_dir / "scatter.svg", scan_rows, selection, tau=tau, epsilon=epsilon)

    method_specs = {
        "base": None,
        "random": row_to_intervention(selection["random"], generated_only),
        "target": row_to_intervention(selection["target"], generated_only),
        "selective": row_to_intervention(selection["selective"], generated_only),
    }

    all_summary: list[dict[str, Any]] = []
    logs_by_split: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for split in ["test", "ood"]:
        split_logs: dict[str, list[dict[str, Any]]] = {}
        generated_cache: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        print(f"Final evaluation: {split} base", flush=True)
        base_rows = generate_rows(runner, splits[split], method="base", split=split, intervention=None)
        split_logs["base"] = base_rows
        generated_cache[intervention_cache_key(None)] = base_rows
        all_summary.append(
            summarize_against_base(
                base_rows,
                base_rows,
                method="base",
                split=split,
                stats_cfg=stats_cfg,
                seed=seed,
            )
        )
        for method in ["random", "target", "selective"]:
            intervention = method_specs[method]
            meta = selection[method]
            key = intervention_cache_key(intervention)
            print(f"Final evaluation: {split} {method}", flush=True)
            if key in generated_cache:
                rows = clone_rows_for_method(generated_cache[key], method, meta)
            else:
                rows = generate_rows(
                    runner,
                    splits[split],
                    method=method,
                    split=split,
                    intervention=intervention,
                    selection_meta=meta,
                )
                generated_cache[key] = rows
            split_logs[method] = rows
            all_summary.append(
                summarize_against_base(
                    rows,
                    base_rows,
                    method=method,
                    split=split,
                    stats_cfg=stats_cfg,
                    seed=seed,
                )
            )
        logs_by_split[split] = split_logs
        write_jsonl(run_dir / f"{split}_logs.jsonl", [row for rows in split_logs.values() for row in rows])

    write_csv(run_dir / "summary.csv", all_summary)
    write_json(run_dir / "summary.json", {"run_id": run_id, "selection": selection, "decision": decision, "summary": all_summary})

    showcase = find_showcase(logs_by_split["test"], seed)
    write_json(run_dir / "showcase.json", showcase)
    markdown_report(
        run_dir / "report.md",
        run_id=run_id,
        summary_rows=all_summary,
        selection=selection,
        decision=decision,
        example=showcase,
    )
    print(json.dumps({"run_id": run_id, "run_dir": str(run_dir), "decision": decision, "selection": selection}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
