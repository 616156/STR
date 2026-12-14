"""Prepare immutable, grouped GSM8K splits and document-level generic replay.

CPU only; no tokenizer/model access. Test selection cannot depend on outputs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata

try:
    from .scoring import canonical_numeric
except ImportError:
    from scoring import canonical_numeric

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT / "experiment/outputs/reviewer2_joint_format_v2_20261111/data"
SPLIT_COUNTS = {"A_train": 128, "B_train": 128, "A_dev": 32, "B_dev": 32, "test": 128}
PREFIX = "reviewer2-joint-format-v1-20261111"
SOURCE_REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
PLAIN_TEMPLATE = "Solve the following math problem. Show your reasoning and give the final numerical answer.\n\n{question}"
FORMAT_TEMPLATE = (
    "Solve the following math problem. Return your entire response as one strict JSON object "
    "with exactly two keys: \"solution\" (a nonempty string containing your reasoning) and "
    "\"answer\" (a numeric string or number containing only the final numerical answer). "
    "Do not include Markdown fences or any text outside the JSON object.\n\n{question}")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_question(question: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", question).casefold()))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()]


def freeze_bytes(path: Path, content: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise RuntimeError(f"Refusing to overwrite frozen file: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(content)


def freeze_json(path: Path, obj):
    freeze_bytes(path, (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode())


def freeze_jsonl(path: Path, rows: list[dict]):
    freeze_bytes(path, "".join(json.dumps(r, ensure_ascii=False, sort_keys=True).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029").replace("\u0085", "\\u0085") + "\n" for r in rows).encode())


def load_split(name: str, data_dir: str | Path = DEFAULT_DATA_DIR) -> list[dict]:
    if name not in SPLIT_COUNTS:
        raise ValueError(f"Unknown split {name!r}")
    return read_jsonl(Path(data_dir) / f"{name}.jsonl")


def group_questions(rows: list[dict]):
    """Connected components of exact normalized or >=.8 word-5gram Jaccard."""
    parent = list(range(len(rows)))
    inverted = defaultdict(list)
    grams = []
    exact = {}
    edges = []

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b, kind):
        aroot, broot = find(a), find(b)
        if aroot != broot:
            parent[max(aroot, broot)] = min(aroot, broot)
        edges.append({"left": rows[a]["id"], "right": rows[b]["id"], "rule": kind})

    for i, row in enumerate(rows):
        norm = normalize_question(row["question"])
        row["question_hash"] = digest(norm)
        words = norm.split()
        current = set(tuple(words[j:j + 5]) for j in range(max(0, len(words) - 4)))
        grams.append(current)
        if norm in exact:
            union(i, exact[norm], "normalized_exact")
        else:
            exact[norm] = i
        shared = Counter(j for gram in current for j in inverted[gram])
        for j, overlap in shared.items():
            total = len(current) + len(grams[j]) - overlap
            if total and overlap * 5 >= total * 4:
                union(i, j, "word_5gram_jaccard_ge_0.8")
        for gram in current:
            inverted[gram].append(i)
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    by_group = {}
    for members in groups.values():
        ident = digest("\n".join(sorted({rows[i]["question_hash"] for i in members})))
        by_group[ident] = members
        for i in members:
            rows[i]["group_id"] = ident
    return by_group, edges


def make_record(row: dict, split: str):
    original = row["answer"]
    reasoning, marker, gold = original.rpartition("####")
    if not marker:
        raise ValueError(f"No GSM8K gold marker in {row['id']}")
    value = canonical_numeric(gold.strip())
    solution = re.sub(r"<<.*?>>", "", reasoning, flags=re.S).strip()
    if not solution:
        raise ValueError("Empty source solution")
    return {"id": row["id"], "source_split": row["source_split"],
            "source_index": row["source_index"], "question": row["question"],
            "gold_numeric": value,
            "plain_prompt": PLAIN_TEMPLATE.format(question=row["question"]),
            "format_prompt": FORMAT_TEMPLATE.format(question=row["question"]),
            "gold_plain": solution + "\n#### " + value,
            "gold_json": json.dumps({"solution": solution, "answer": value}, ensure_ascii=False, separators=(",", ":")),
            "question_hash": row["question_hash"], "group_id": row["group_id"], "split": split}


def prepare(data_dir: Path = DEFAULT_DATA_DIR):
    import pandas as pd
    sources = {"train": ROOT / "experiment/cache/v16/gsm8k_train.parquet",
               "test": ROOT / "experiment/cache/v6/gsm8k/main/test-00000-of-00001.parquet"}
    rows, source_manifest = [], {}
    for split, path in sources.items():
        frame = pd.read_parquet(path)
        source_manifest[split] = {"path": str(path), "sha256": sha(path), "count": len(frame),
                                  "official_url": f"https://raw.githubusercontent.com/openai/grade-school-math/{SOURCE_REVISION}/grade_school_math/data/{split}.jsonl"}
        for index, row in frame.iterrows():
            rows.append({"id": f"gsm8k:{split}:{index:05d}", "source_split": split,
                         "source_index": int(index), "question": row["question"], "answer": row["answer"]})
    if [source_manifest[x]["count"] for x in ["train", "test"]] != [7473, 1319]:
        raise ValueError("Unexpected official source counts")
    groups, edges = group_questions(rows)
    by_id = {r["id"]: r for r in rows}
    exclusions, exclusion_sources = set(), []
    old_dir = ROOT / "experiment/outputs/general_capability_str_20261109/data"
    for name in ["protection_train.jsonl", "protection_dev.jsonl"]:
        path = old_dir / name
        old = [r for r in read_jsonl(path) if r.get("capability") == "gsm8k"]
        exclusion_sources.append({"path": str(path), "sha256": sha(path), "gsm8k_count": len(old)})
        for row in old:
            ident = f"gsm8k:{row['source_split']}:{row['source_index']:05d}"
            assert normalize_question(row["question"]) == normalize_question(by_id[ident]["question"])
            exclusions.add(ident)
    assert len(exclusions) == 160
    display_ids = [f"gsm8k:train:{i:05d}" for i in range(3)]
    exclusions.update(display_ids)
    forbidden_groups = {by_id[ident]["group_id"] for ident in exclusions}
    test_groups = {r["group_id"] for r in rows if r["source_split"] == "test"}
    pools = {}
    for source_split in ["train", "test"]:
        pool = []
        for group_id, indexes in groups.items():
            if group_id in forbidden_groups or (source_split == "train" and group_id in test_groups):
                continue
            eligible = [rows[i] for i in indexes if rows[i]["source_split"] == source_split]
            if eligible:
                pool.append(min(eligible, key=lambda r: r["id"]))
        pools[source_split] = sorted(pool, key=lambda r: (digest(PREFIX + ":" + source_split + ":" + r["id"]), r["id"]))
    selected, offset = {}, 0
    for split in ["A_train", "B_train", "A_dev", "B_dev"]:
        selected[split] = [make_record(r, split) for r in pools["train"][offset:offset + SPLIT_COUNTS[split]]]
        offset += SPLIT_COUNTS[split]
    selected["test"] = [make_record(r, "test") for r in pools["test"][:SPLIT_COUNTS["test"]]]
    assert {s: len(v) for s, v in selected.items()} == SPLIT_COUNTS
    assert len({r["group_id"] for split in selected.values() for r in split}) == sum(SPLIT_COUNTS.values())
    for split, records in selected.items():
        freeze_jsonl(data_dir / f"{split}.jsonl", records)
    # Freeze test immediately, before any directions, hyperparameter selection,
    # training, generation, scoring, or outcome-dependent inspection.
    freeze_json(data_dir / "test_lock.json", {"frozen": True, "selection_prefix": PREFIX,
        "file_sha256": sha(data_dir / "test.jsonl"), "ids": [r["id"] for r in selected["test"]],
        "question_hashes": [r["question_hash"] for r in selected["test"]],
        "group_ids": [r["group_id"] for r in selected["test"]], "n": 128,
        "no_test_based_tuning": True, "frozen_before_any_model_execution": True})
    freeze_json(data_dir / "group_audit.json", {"groups": {g: [rows[i]["id"] for i in members] for g, members in groups.items() if len(members) > 1},
        "edges": edges, "excluded_ids": sorted(exclusions), "excluded_group_ids": sorted(forbidden_groups),
        "train_groups_overlapping_any_official_test_excluded": sorted({r["group_id"] for r in rows if r["source_split"] == "train"} & test_groups)})

    replay_dir = ROOT / "experiment/outputs/reviewer2_qwen_20261110/shared/replay"
    replay = {}
    selected_questions = {normalize_question(r["question"]): r["id"]
                          for records in selected.values() for r in records}
    for split, n in [("train", 256), ("dev", 64)]:
        path = replay_dir / f"{split}_documents.jsonl"
        documents = read_jsonl(path)
        assert len({r["id"] for r in documents}) == len(documents)
        for r in documents:
            assert digest(r["prompt"] + "\n" + r["response"]) == r["text_sha256"]
        ranked = sorted(documents, key=lambda r: (digest("reviewer2-joint-format-replay-v1:" + r["id"]), r["id"]))
        excluded, eligible_documents = [], []
        for document in ranked:
            normalized = normalize_question(document["prompt"] + "\n" + document["response"])
            overlaps = [ident for question, ident in selected_questions.items() if question in normalized]
            if overlaps:
                excluded.append({"id": document["id"], "reason": "contains_normalized_selected_GSM8K_question", "overlaps": overlaps})
            else:
                eligible_documents.append(document)
        chosen = eligible_documents[:n]
        assert len(chosen) == n
        out = data_dir / f"replay_{split}_documents.jsonl"
        freeze_jsonl(out, chosen)
        replay[split] = {"path": str(out), "sha256": sha(out), "source_path": str(path), "source_sha256": sha(path),
                         "source_count": len(documents), "count": n, "ids": [r["id"] for r in chosen],
                         "text_sha256s": [r["text_sha256"] for r in chosen], "excluded_overlap_documents": excluded,
                         "overlap_check": "NFKC/casefold/word-normalized complete selected question contained in prompt+response; all A/B train/dev and frozen test questions checked; skip overlaps in fixed hash ranking"}
    assert not set(replay["train"]["ids"]) & set(replay["dev"]["ids"])
    freeze_json(data_dir / "replay_manifest.json", {"frozen": True, "selection": "ascending SHA256('reviewer2-joint-format-replay-v1:' + id), then id, independently within source train/dev",
        "tokenization": "Native chat per complete document; each document independently split into at most 256 tokens; keep every final ragged segment. No document concatenation, truncation, or reuse of old token caches.",
        "documents_kept_complete": True, "train_dev_disjoint": True, **replay})
    manifest = {"frozen": True, "version": PREFIX, "source": "openai/gsm8k main", "source_license": "MIT",
        "official_repository_revision": SOURCE_REVISION, "sources": source_manifest,
        "counts": SPLIT_COUNTS, "pool_group_counts": {s: len(p) for s, p in pools.items()},
        "grouping": {"normalization": "Unicode NFKC, casefold, Unicode word tokens, single spaces",
                     "relation": "normalized exact OR word-5gram set Jaccard >= 0.8; transitive connected components over all 7473 train + 1319 test questions",
                     "groups": len(groups), "duplicate_edges": len(edges),
                     "one_representative_per_group": "lowest lexicographic source ID",
                     "all_splits_group_disjoint": True, "all_official_test_groups_excluded_from_train": True},
        "exclusions": {"historical_protection_sources": exclusion_sources, "historical_protection_ids": 160,
                       "display_train_indices": [0, 1, 2], "entire_groups_excluded": True},
        "selection": {"order": "ascending (SHA256(prefix + ':' + source_split + ':' + id), id)", "prefix": PREFIX,
                      "train_chunks_in_order": ["A_train:128", "B_train:128", "A_dev:32", "B_dev:32"],
                      "test": "first 128 eligible official test groups", "outcome_based_selection": False},
        "plain_template": PLAIN_TEMPLATE, "format_template": FORMAT_TEMPLATE,
        "gold_construction": "Remove <<...>> calculation annotations; solution is original explanation before ####; gold_plain preserves explanation plus #### canonical answer; gold_json has solution then answer, compact JSON, answer numeric string. No manually appended EOS.",
        "files": {p.name: sha(p) for p in sorted(data_dir.glob('*')) if p.is_file() and p.name != "manifest.json"},
        "selected_ids": {s: [r["id"] for r in v] for s, v in selected.items()},
        "preparation_code_sha256": sha(Path(__file__)), "scoring_code_sha256_at_preparation": sha(Path(__file__).with_name("scoring.py"))}
    freeze_json(data_dir / "manifest.json", manifest)
    print(json.dumps({"ready": True, "data_dir": str(data_dir), "counts": SPLIT_COUNTS,
                      "manifest_sha256": sha(data_dir / "manifest.json"), "test_sha256": sha(data_dir / "test.jsonl"),
                      "replay_counts": {s: replay[s]["count"] for s in replay}}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    prepare(args.data_dir)
