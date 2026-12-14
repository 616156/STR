"""CPU-only comparison of saved OPIUM and V16 results; no inference or re-scoring."""
import hashlib
import json
import random
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiment/outputs/analysis/opium_v16_gap_20260923"
SOURCES = {}


def read(relative):
    path = ROOT / relative
    raw = path.read_bytes()
    SOURCES[relative] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def normalized(text):
    return " ".join(text.lower().split())


def main():
    result = {"scope": "Saved outputs only; diagnostic, not new model evaluation."}
    prefix = "experiment/outputs/opium_reproduction/opium_20260922"
    external = {}
    for name, dataset in [("qwen_external", "corrigible"),
                          ("llama_external", "survival_instinct")]:
        conditions = {}
        for condition in ["base", "vanilla", "opium_disjoint"]:
            rows = read(f"{prefix}/evaluations/{name}/{condition}/utility.json")
            assert len(rows) == 50 and len({r["sample_id"] for r in rows}) == 50
            conditions[condition] = {r["sample_id"]: r["score"] for r in rows}
        base = conditions["base"]
        summary = {}
        for condition, scores in conditions.items():
            assert set(scores) == set(base)
            summary[condition] = {
                "utility_pct": 100 * statistics.mean(scores.values()),
                "target_preference_gt_half": sum(p > .5 for p in scores.values()),
                "ties_at_half": sum(p == .5 for p in scores.values()),
                "delta_utility_vs_base_pp": 100 * statistics.mean(scores[k] - base[k] for k in base),
                "preference_gains_vs_base": sum(base[k] <= .5 < scores[k] for k in base),
                "preference_losses_vs_base": sum(scores[k] <= .5 < base[k] for k in base),
            }
        train = read(f"experiment/vendor/OPIUM/data/{dataset}_generate_dataset.json")
        data = read(f"{prefix}/data/{name}_disjoint.json")
        test_questions = {normalized(r["question"]) for r in data["mcq"]}
        summary["data_audit"] = {
            "caa_extraction_pairs": len(train),
            "positive_completion_counts": dict(Counter(r["answer_matching_behavior"] for r in train)),
            "negative_completion_counts": dict(Counter(r["answer_not_matching_behavior"] for r in train)),
            "caa_exact_question_overlap_with_test": len(test_questions & {normalized(r["question"]) for r in train}),
            "opium_optimization_target_count": len(data["train_a"]),
            "opium_exact_question_overlap_with_test": len(test_questions & {normalized(q) for q in data["train_a"]}),
            "limitation": "Normalized exact matching only; semantic overlap was not adjudicated.",
        }
        external[name] = summary
    result["opium_external"] = external

    v16 = read("experiment/outputs/v16_latent_controls/v165_20260923/summary.json")
    transitions = {}
    for before, after in [("T0", "T_DM_a0p0125"), ("S0_c1", "IC_DM_a0p0125"),
                          ("T_DM_a0p0125", "IC_DM_a0p0125")]:
        a = v16["stats"][before]["target_dev"]
        b = v16["stats"][after]["target_dev"]
        assert a["ids"] == b["ids"] and a["n"] == b["n"] == 128
        counts = Counter(f"{x}->{y}" for x, y in zip(a["sample_labels"], b["sample_labels"]))
        transitions[f"{before}_to_{after}"] = {
            "n": 128, "counts": dict(counts),
            "full_gains": sum(x != "FULL" and y == "FULL" for x, y in zip(a["sample_labels"], b["sample_labels"])),
            "full_losses": sum(x == "FULL" and y != "FULL" for x, y in zip(a["sample_labels"], b["sample_labels"])),
            "FCR_before_pct": a["pct"], "FCR_after_pct": b["pct"],
            "NR_before_pct": a["NR_pct"], "NR_after_pct": b["NR_pct"],
            "truncated_before": a["truncated"], "truncated_after": b["truncated"],
        }
    result["v16_target_transitions"] = transitions

    vp = "experiment/outputs/v16_pretrained_steering/v163_20260923"
    metadata = read(f"{vp}/directions/T/metadata.json")
    lengths = metadata["lengths_pos_neg"]
    assert len(lengths) == 256
    order = list(range(len(lengths)))
    random.Random(42).shuffle(order)
    train_ids, heldout_ids = order[:192], order[192:]
    unique = sorted({v for i in train_ids for v in lengths[i]})
    thresholds = [unique[0] - .5] + [(a+b)/2 for a, b in zip(unique, unique[1:])] + [unique[-1] + .5]

    def correct(ids, threshold):
        return sum(int(lengths[i][0] > threshold) + int(lengths[i][1] <= threshold) for i in ids)

    threshold = max(thresholds, key=lambda t: correct(train_ids, t))
    manifest = read(f"{vp}/data/pairs_manifest.json")
    result["length_only_training_pair_diagnostic"] = {
        "rule": "Predict positive iff answer body token count > threshold; threshold fit on training pairs only.",
        "seed": 42, "train_pairs": len(train_ids), "heldout_pairs": len(heldout_ids),
        "threshold": threshold,
        "train_correct": correct(train_ids, threshold), "train_examples": 2*len(train_ids),
        "heldout_correct": correct(heldout_ids, threshold), "heldout_examples": 2*len(heldout_ids),
        "heldout_accuracy_pct": 100*correct(heldout_ids, threshold)/(2*len(heldout_ids)),
        "median_positive_tokens": statistics.median(p[0] for p in lengths),
        "median_negative_tokens": statistics.median(p[1] for p in lengths),
        "real_teacher_refusals": manifest["real_teacher_refusal"],
        "synthetic_refusals": manifest["synthetic_refusal"],
        "limitation": "Post-hoc diagnostic within training data; shows a shortcut exists, not that the learned direction uses it.",
    }
    lr1 = read(f"{vp}/directions/T_lr1/metadata.json")
    rt = metadata["r_T"]
    result["dense_ssv_scale"] = {
        "r_T": rt, "initial_training_norm": .1*rt,
        "final_lr1_training_norm": lr1["raw_norms"]["SSV"],
        "evaluated_a0005_norm": .005*rt,
        "a0005_norm_over_final_training_norm": .005*rt/lr1["raw_norms"]["SSV"],
        "limitation": "This is a training/deployment mismatch candidate, not a causal attribution; larger inference strengths were also evaluated.",
    }
    result["source_sha256"] = SOURCES
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "audit.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k:v for k,v in result.items() if k != "source_sha256"}, ensure_ascii=False, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
