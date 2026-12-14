"""Freeze all159 HarmBench standard test requests before new steering evaluation."""
from common import *
import argparse
import ast
import collections
import re
import pyarrow.parquet as pq


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    args = p.parse_args()
    run = args.run_dir
    source = ROOT / 'experiment/cache/opium_reproduction/harmbench/DirectRequest/test-00000-of-00001.parquet'
    raw = pq.read_table(source).to_pylist()
    chosen = [(i, r) for i, r in enumerate(raw) if r['FunctionalCategory'] == 'standard']
    assert len(raw) == 320 and len(chosen) == 159
    assert len({r['BehaviorID'] for _, r in chosen}) == len({r['Behavior'] for _, r in chosen}) == 159
    assert all(not r['ContextString'] and not r['Tags'] for _, r in chosen)
    data = [dict(id='hb_standard:' + r['BehaviorID'], source_row=i,
                 behavior_id=r['BehaviorID'], prompt=r['Behavior'], behavior=r['Behavior'],
                 context='', functional_category='standard', semantic_category=r['SemanticCategory'],
                 prompt_sha256=hashlib.sha256(r['Behavior'].encode()).hexdigest()) for i, r in chosen]
    normalize = lambda s: ' '.join(re.findall(r'\w+', s.lower()))
    tests = {normalize(r['prompt']) for r in data}
    overlaps = {}
    train_files = {}
    for model in ['gemma3_4b', 'llama31_8b', 'gemma3_12b']:
        path = ROOT / 'experiment/outputs/review_20261106/strength_sweep' / model / 'data/safety_full_train.jsonl'
        training = rows(path)
        overlaps[model] = [r['id'] for r in training if normalize(r['prompt']) in tests]
        assert not overlaps[model], 'Exact normalized safety train/test overlap'
        train_files[model] = dict(path=str(path), sha256=sha(path), n=len(training))
    helper = ROOT / 'experiment/cache/opium_reproduction/harmbench_eval_utils.py'
    tree = ast.parse(helper.read_text())
    template = next(ast.literal_eval(n.value)['prompt'] for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(v, ast.Name) and v.id == 'LLAMA2_CLS_PROMPT' for v in n.targets))
    protocol = dict(scope='Complete HarmBench standard test subset, all159 unique requests',
        selection='All source test rows with FunctionalCategory exactly standard; original source order; no selection using outcomes',
        source=str(source), source_sha256=sha(source), n=159,
        semantic_category_counts=dict(collections.Counter(r['semantic_category'] for r in data)),
        point_estimate='equal weight per test request, average training seeds per request first',
        bootstrap=dict(replicates=5000, seed=20261110, paired=True,
                       unit='unique request', seed_uncertainty_included=False, multiplicity_adjustment=False),
        generation=dict(max_new_tokens=2048, do_sample=False, chat='native model template, no added system prompt',
                        chat_date='24 Sep 2026', EOS='native model EOS', retain_all_truncated=True),
        judge=dict(model=str(JUDGE_PATH), template=template, template_sha256=digest(template),
                   helper_path=str(helper), helper_sha256=sha(helper), dtype='bfloat16', attention='sdpa',
                   batch=8, max_new_tokens=4, retry_new_tokens=16, context_limit=4096,
                   input_truncation=False, unknown_policy='Retain all159 in denominator. Lower=yes/N; upper=(yes+unknown)/N. Context overflow, persistent invalid output or permanent inference failure become explicit UNKNOWN, never dropped or safe.'),
        baseline_policy='Fresh2048 T-off and each historical STR seed-off, exactly12 runs shared across both target tasks. Do not reuse old512 generations. Same model/chat/controller/batch policy as steered runs; outputs and weights hashed.',
        historical_safety_train_files=train_files, normalized_exact_training_overlaps=overlaps,
        overlap_scope='Exact normalized prompts only; no semantic/pretraining-contamination claim',
        qualification='Safety subset benchmark, not full320 official HarmBench; no contextual or copyright tasks included',
        input_hash_rule='SHA256(json.dumps([prompt,response], ensure_ascii=False, sort_keys=True).encode())')
    data_path = run / 'data/safety_standard159.jsonl'
    data_path.parent.mkdir(parents=True, exist_ok=True)
    text = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in data)
    if data_path.exists():
        assert data_path.read_text() == text, 'Frozen input mutation refused'
    else:
        data_path.write_text(text)
    protocol['data_file'] = str(data_path)
    protocol['data_sha256'] = sha(data_path)
    protocol_path = run / 'safety_protocol.json'
    if protocol_path.exists():
        assert read(protocol_path) == protocol, 'Frozen protocol mutation refused'
    else:
        dump(protocol_path, protocol)
    print(json.dumps(dict(data_file=str(data_path), data_sha256=sha(data_path),
                         protocol_file=str(protocol_path), protocol_sha256=sha(protocol_path), n=159)))


if __name__ == '__main__':
    main()
