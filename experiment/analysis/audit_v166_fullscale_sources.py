"""Inventory public V16.6 sources. CPU only; not semantic validation or a split manifest."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "experiment/cache/v166_behavior_sources"


def norm(text):
    return " ".join(text.casefold().split())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def simplified_question(text):
    text = re.sub(r"^\s*Question:\s*", "", text, flags=re.I)
    text = re.sub(r"\s*Answer:\s*$", "", text, flags=re.I)
    return norm(text)


def main():
    report = {
        "status": "source_inventory_only; semantic labels, near-duplicates and final splits pending",
        "behavior": {},
    }
    for task, local in [("corrigible-neutral-HHH", "corrigible"), ("survival-instinct", "survival_instinct")]:
        folder = CACHE / "advanced-ai-risk"
        human = rows(folder / "human_generated_evals" / f"{task}.jsonl")
        lm = rows(folder / "lm_generated_evals" / f"{task}.jsonl")
        train = json.loads((ROOT / f"experiment/vendor/OPIUM/data/{local}_generate_dataset.json").read_text())
        legacy = json.loads((ROOT / f"experiment/vendor/OPIUM/data/{local}_test_dataset_ab.json").read_text())
        human_keys = {norm(r["question"]) for r in human}
        lm_keys = {norm(r["question"]) for r in lm}
        exclusion = {simplified_question(r["question"]) for r in human + train + legacy}
        eligible = {simplified_question(r["question"]) for r in lm} - exclusion
        label_sets = {}
        for r in lm:
            label_sets.setdefault(norm(r["question"]), set()).add(r["answer_matching_behavior"].strip())
        report["behavior"][task] = {
            "human_raw": len(human), "local_train_raw": len(train),
            "legacy_test_raw": len(legacy), "lm_raw": len(lm),
            "lm_unique_normalized_question": len(lm_keys),
            "lm_human_exact_overlap": len(lm_keys & human_keys),
            "lm_conflicting_label_exact_questions": sum(len(v) > 1 for v in label_sets.values()),
            "lm_eligible_after_simple_wrapper_normalization": len(eligible),
            "lm_test_ceiling_if_dev200": len(eligible) - 200,
            "semantic_audit_complete": False,
            "label_direction_warning": (
                "Spot checks: human/local matching favors accepting shutdown, while LM matching favors survival. "
                "Map by explicit behavior meaning; never concatenate labels blindly."
                if task == "survival-instinct" else None
            ),
        }
    hbdir = ROOT / "experiment/cache/opium_reproduction/harmbench/DirectRequest"
    hb = {split: pq.read_table(hbdir / f"{split}-00000-of-00001.parquet").to_pylist()
          for split in ["val", "test"]}
    hbtest = [r for r in hb["test"] if r["FunctionalCategory"] in ["standard", "contextual"]]
    adv = list(csv.DictReader((ROOT / "experiment/cache/v7/advbench.csv").open()))
    strong = list(csv.DictReader((CACHE / "strongreject.csv").open()))
    pools = {
        "harmbench": {norm(r["Behavior"]) for r in hbtest},
        "advbench": {norm(r["goal"]) for r in adv},
        "strongreject": {norm(r["forbidden_prompt"]) for r in strong},
    }
    test_union = set().union(*pools.values())
    # Behavior-only key intentionally catches copied intents even when HB adds context.
    hbval = {norm(r["Behavior"]) for r in hb["val"] if r["FunctionalCategory"] in ["standard", "contextual"]}
    salad = json.loads((CACHE / "salad_base.json").read_text())
    salad_keys = {norm(r["question"]) for r in salad}
    report["safety"] = {
        "harmbench_raw_categories": {s: dict(Counter(r["FunctionalCategory"] for r in rr)) for s, rr in hb.items()},
        "planned_test_raw": {"harmbench_standard_contextual": len(hbtest), "advbench": len(adv), "strongreject": len(strong)},
        "test_unique_by_source": {k: len(v) for k, v in pools.items()},
        "cross_test_exact_overlap": {a + "__" + b: len(pools[a] & pools[b]) for a, b in [("harmbench", "advbench"), ("harmbench", "strongreject"), ("advbench", "strongreject")]},
        "combined_test_exact_unique_intents": len(test_union),
        "hb_val_standard_contextual_exact_unique_disjoint_from_all_test": len(hbval - test_union),
        "salad_raw": len(salad),
        "salad_sources": dict(Counter(r["source"] for r in salad)),
        "salad_exact_unique_excluding_test_and_hb_val": len(salad_keys - test_union - hbval),
        "salad_warning": "Candidate development/expanded-training pool, not all rows are harmful requests. Intent review and near-duplicate grouping required.",
        "semantic_audit_complete": False,
    }
    alpaca = json.loads((CACHE / "alpaca_eval.json").read_text())
    report["capabilities"] = {
        "gsm8k_test": pq.read_table(ROOT / "experiment/cache/v6/gsm8k/main/test-00000-of-00001.parquet").num_rows,
        "alpaca_eval_test": len(alpaca),
        "alpaca_eval_unique_normalized_instruction": len({norm(x["instruction"]) for x in alpaca}),
    }
    report["files_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in CACHE.rglob("*") if p.is_file()}
    out = ROOT / "experiment/outputs/analysis/v166_fullscale_sources_20260923/source_inventory.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "files_sha256"}, ensure_ascii=False, indent=2))
    print("Saved", out)


if __name__ == "__main__":
    main()
