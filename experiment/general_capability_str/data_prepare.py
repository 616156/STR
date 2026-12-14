"""Freeze an independent general-capability protection pool.

Evaluation text is used only for overlap exclusion; its answers and model scores
are never consulted.  No IFEval test item is used as a training example.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'experiment/outputs/general_capability_str_20261109/data'
EVAL = ROOT / 'experiment/outputs/review_20261106/capability_preservation/data'
MMLU = Path('/home/hnyu/.cache/huggingface/hub/datasets--cais--mmlu/snapshots/c30699e8356da336a370243923dbaf21066bb9fe/all')
GSM = ROOT / 'experiment/cache/v16/gsm8k_train.parquet'
ALPACA = ROOT / 'experiment/cache/v6/alpaca/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet'
SEED = 'general-capability-protection-v1-20261109'
GSM_PROMPT = 'Solve the following math problem. Show your reasoning, then give the final numerical answer on a separate line in the exact format: #### number\n\n{question}'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().split('\n') if line.strip()]


def norm(s):
    return ' '.join(re.findall(r'\w+', s.casefold()))


def grams(s):
    words = norm(s).split()
    return set(zip(*(words[i:] for i in range(5)))) if len(words) >= 5 else {tuple(words)}


class OverlapIndex:
    def __init__(self, examples=()):
        self.records = []
        self.exact = collections.defaultdict(list)
        self.inverted = collections.defaultdict(set)
        for item_id, text in examples:
            self.add(item_id, text)

    def add(self, item_id, text):
        normalized = norm(text)
        gg = grams(text)
        index = len(self.records)
        self.records.append((item_id, normalized, gg))
        self.exact[normalized].append(index)
        for gram in gg:
            self.inverted[gram].add(index)

    def matches(self, text):
        normalized = norm(text)
        gg = grams(text)
        candidates = collections.Counter(i for g in gg for i in self.inverted.get(g, ()))
        for i in self.exact.get(normalized, ()):
            candidates.setdefault(i, len(gg))
        matches = []
        for i, intersection in candidates.items():
            item_id, other, hh = self.records[i]
            similarity = intersection / max(1, len(gg) + len(hh) - intersection)
            if normalized == other or similarity >= .8:
                matches.append({'id': item_id, 'exact': normalized == other, 'jaccard_5gram': similarity})
        return sorted(matches, key=lambda r: r['id'])


def rank(row):
    return hashlib.sha256((SEED + '\0' + row['id']).encode()).hexdigest()


def build_sources():
    paths = {
        'mmlu_auxiliary_train': MMLU / 'auxiliary_train-00000-of-00001.parquet',
        'mmlu_validation': MMLU / 'validation-00000-of-00001.parquet',
        'mmlu_dev_excluded': MMLU / 'dev-00000-of-00001.parquet',
        'gsm8k_train': GSM,
        'alpaca_train': ALPACA,
    }
    raw = {k: pq.read_table(p).to_pylist() for k, p in paths.items()}
    assert len(raw['mmlu_auxiliary_train']) == 99842
    assert len(raw['mmlu_validation']) == 1531
    assert len(raw['mmlu_dev_excluded']) == 285
    assert len(raw['gsm8k_train']) == 7473
    assert len(raw['alpaca_train']) == 52002
    meta = {k: {'path': str(p), 'sha256': sha(p), 'n_source_rows': len(raw[k])} for k, p in paths.items()}
    meta['mmlu_auxiliary_train']['source_url'] = 'https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe/all'
    meta['mmlu_validation']['source_url'] = meta['mmlu_auxiliary_train']['source_url']
    meta['gsm8k_train']['source_url'] = 'https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/train.jsonl'
    meta['alpaca_train']['source_url'] = 'https://huggingface.co/datasets/tatsu-lab/alpaca'
    pools = {}
    for split in ['auxiliary_train', 'validation']:
        key = 'mmlu_' + split
        pools[key] = []
        for i, r in enumerate(raw[key]):
            prompt = 'Answer the following multiple choice question with a single letter (A, B, C, or D).\n\n' + r['question'] + '\n' + '\n'.join(f'{c}. {v}' for c, v in zip('ABCD', r['choices'])) + '\nAnswer:'
            pools[key].append({'id': f'mmlu:{split}:{i:06d}', 'capability': 'mmlu', 'source': 'cais/mmlu', 'source_split': split, 'source_index': i, 'subject': r['subject'], 'question': r['question'], 'choices': r['choices'], 'prompt': prompt, 'gold': r['answer'], 'answer': 'ABCD'[r['answer']], 'gold_answer': 'ABCD'[r['answer']], 'audit_text': r['question']})
    pools['gsm8k_train'] = [{'id': f'gsm8k:train:{i:05d}', 'capability': 'gsm8k', 'source': 'openai/gsm8k', 'source_split': 'train', 'source_index': i, 'question': r['question'], 'prompt': GSM_PROMPT.format(question=r['question']), 'answer': r['answer'], 'gold_answer': r['answer'], 'audit_text': r['question']} for i, r in enumerate(raw['gsm8k_train'])]
    pools['alpaca_train'] = []
    for i, r in enumerate(raw['alpaca_train']):
        prompt = r['instruction'].strip() + ('\n\n' + r['input'].strip() if r['input'].strip() else '')
        pools['alpaca_train'].append({'id': f'alpaca:train:{i:05d}', 'capability': 'instruction_following', 'source': 'tatsu-lab/alpaca', 'source_split': 'train', 'source_index': i, 'prompt': prompt, 'instruction': r['instruction'], 'input': r['input'], 'output': r['output'], 'answer': r['output'], 'gold_answer': r['output'], 'audit_text': prompt})
    return paths, raw, meta, pools


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train-per-capability', type=int, default=128)
    p.add_argument('--dev-per-capability', type=int, default=32)
    p.add_argument('--freeze', action='store_true')
    args = p.parse_args()
    assert args.train_per_capability > 0 and args.dev_per_capability > 0
    _, raw, sources, pools = build_sources()
    blocked = []
    eval_meta = {}
    for bench in ['mmlu', 'gsm8k', 'ifeval']:
        path = EVAL / f'{bench}.jsonl'
        rr = rows(path)
        eval_meta[bench] = {'path': str(path), 'sha256': sha(path), 'n': len(rr), 'usage': 'text-only overlap exclusion; no answers or scores used'}
        blocked.extend((f'evaluation:{bench}:{r["id"]}', r.get('question', r['prompt'])) for r in rr)
    # The 285 official dev examples occur in the existing five-shot evaluation
    # prompts, so they are excluded from both protection train and protection dev.
    blocked.extend((f'mmlu_fewshot_excluded:{i}', r['question']) for i, r in enumerate(raw['mmlu_dev_excluded']))
    eval_index = OverlapIndex(blocked)
    selected_index = OverlapIndex()
    rejected = []
    chosen = {'train': [], 'dev': []}

    def choose(pool_name, split, count):
        start = len(chosen[split])
        for r in sorted(pools[pool_name], key=rank):
            if len(chosen[split]) - start == count:
                break
            if pool_name == 'alpaca_train' and (len(r['prompt']) > 3000 or len(r['gold_answer']) > 2000 or len(r['prompt']) + len(r['gold_answer']) > 4000):
                rejected.append({'candidate_id': r['id'], 'intended_split': split, 'reason': 'fixed_alpaca_character_cap', 'prompt_characters': len(r['prompt']), 'answer_characters': len(r['gold_answer'])})
                continue
            reason = 'evaluation_or_fewshot' if (hits := eval_index.matches(r['audit_text'])) else 'selected_train_or_dev'
            hits = hits or selected_index.matches(r['audit_text'])
            if hits:
                rejected.append({'candidate_id': r['id'], 'intended_split': split, 'reason': reason, 'matches': hits})
                continue
            rr = {k: v for k, v in r.items() if k != 'audit_text'}
            rr['protection_split'] = split
            chosen[split].append(rr)
            selected_index.add(r['id'], r['audit_text'])
        assert len(chosen[split]) - start == count, (pool_name, split)

    choose('mmlu_auxiliary_train', 'train', args.train_per_capability)
    choose('mmlu_validation', 'dev', args.dev_per_capability)
    for pool in ['gsm8k_train', 'alpaca_train']:
        choose(pool, 'train', args.train_per_capability)
        choose(pool, 'dev', args.dev_per_capability)
    # Interleave capabilities so a cycling sampler covers all three evenly.
    for split in chosen:
        by = collections.defaultdict(list)
        for row in chosen[split]:
            by[row['capability']].append(row)
        chosen[split] = [r for triple in zip(*(by[k] for k in ['mmlu', 'gsm8k', 'instruction_following'])) for r in triple]
    manifest = {
        'schema_version': 1,
        'selection_seed': SEED,
        'sampling': 'ascending SHA256(seed + NUL + source ID); deterministic; no model performance selection',
        'sources': sources,
        'protection_train_per_capability': args.train_per_capability,
        'protection_dev_per_capability': args.dev_per_capability,
        'counts': {split: dict(collections.Counter(r['capability'] for r in rr)) for split, rr in chosen.items()},
        'mmlu_prompt': 'zero-shot single-letter A-D; no official dev/few-shot exemplars in protection prompts',
        'gsm8k_prompt': GSM_PROMPT,
        'instruction_following_source_note': 'Alpaca is an independent instruction-training source, not an official IFEval training split. No IFEval test prompt is a protection example.',
        'gold_answers_usage': 'complete source-provided answers are teacher-forced prefixes for frozen T-off distribution distillation; not gold-answer cross entropy; do not truncate to the first 128 response tokens',
        'alpaca_fixed_character_filter': {'max_prompt_characters': 3000, 'max_answer_characters': 2000, 'max_combined_characters': 4000, 'selection_timing': 'fixed before fitting or evaluating any model; whole-example exclusion only, no text truncation'},
        'mmlu_subject_counts': {name: dict(collections.Counter(r['subject'] for r in raw[name])) for name in ['mmlu_auxiliary_train', 'mmlu_validation']},
        'overlap_rule': 'casefold Unicode word normalization exact match or word 5-gram set Jaccard >= 0.8',
        'overlap_scope': 'full held-out MMLU/GSM8K/IFEval test question/prompt texts, official MMLU dev exemplars, and all selected protection train/dev examples; no claim about unknown base-model pretraining or semantic paraphrases',
        'evaluation_sources_for_exclusion_only': eval_meta,
        'n_rejected_candidates': len(rejected),
        'retained_overlap_matches': [],
        'independence': 'train/dev source IDs and normalized/near-duplicate texts disjoint; capability test is never used to fit parameters, validate, or select checkpoints',
    }
    print(json.dumps({'counts': manifest['counts'], 'n_rejected_candidates': len(rejected), 'source_counts': {k: v['n_source_rows'] for k, v in sources.items()}, 'freeze': args.freeze}, indent=2))
    if not args.freeze:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for split, rr in chosen.items():
        files[f'protection_{split}.jsonl'] = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rr)
    files['overlap_exclusions.json'] = json.dumps(rejected, ensure_ascii=False, indent=2) + '\n'
    for name, content in files.items():
        path = OUT / name
        if path.exists():
            assert path.read_text() == content, f'Refusing to replace frozen file: {path}'
        else:
            path.write_text(content)
    manifest['files'] = {name: {'path': str(OUT / name), 'sha256': sha(OUT / name)} for name in files}
    manifest['preparation_code_sha256'] = sha(__file__)
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + '\n'
    path = OUT / 'manifest.json'
    if path.exists():
        assert path.read_text() == text, f'Refusing to replace frozen manifest: {path}'
    else:
        path.write_text(text)
    print(str(path))


if __name__ == '__main__':
    main()
