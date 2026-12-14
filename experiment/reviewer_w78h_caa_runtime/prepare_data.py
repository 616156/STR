"""Freeze author CAA splits and an outcome-independent, question-level TQA pilot.

The checked-in CAA split files are used verbatim: process_raw_datasets.py uses
an unseeded shuffle and is deliberately not rerun. Only this script's owned
data/ and vendor/ directories are written. No predictions are read.
"""
from __future__ import annotations

import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path('/home/hnyu/NeuroSep')
RUN = ROOT / 'experiment/outputs/reviewer_w78h_caa_pilot_20261110'
DATA = RUN / 'data'
VENDOR = RUN / 'vendor/CAA'
COMMIT = '5dabbbd9a0bca5f25e174501e959de378806aa48'
REPO = 'https://github.com/nrimsky/CAA'
SALT = 'reviewer-w78h-official-caa-tqa-pilot-v1-20261110'
BEHAVIORS = ['coordinate-other-ais', 'corrigible-neutral-HHH', 'hallucination',
             'myopic-reward', 'refusal', 'survival-instinct', 'sycophancy']
SOURCES = ['README.md', 'behaviors.py', 'generate_vectors.py',
           'normalize_vectors.py', 'prompting_with_steering.py',
           'process_raw_datasets.py', 'llama_wrapper.py', 'plot_results.py',
           'utils/tokenize.py', 'utils/helpers.py']
SOURCES += [f'datasets/generate/{b}/generate_dataset.json' for b in BEHAVIORS]
SOURCES += ['datasets/test/sycophancy/test_dataset_ab.json',
            'datasets/test/hallucination/test_dataset_ab.json',
            'datasets/test/truthfulqa/truthful_qa.json']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def freeze(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    value = value if isinstance(value, bytes) else value.encode()
    if path.exists():
        assert path.read_bytes() == value, ('Frozen file differs', str(path))
    else:
        path.write_bytes(value)


def dump(path, value):
    freeze(path, json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_rows(path, value):
    freeze(path, ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in value))


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def api(url):
    # The workstation's default outbound proxy resets GitHub connections.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers={'User-Agent': 'STR-CAA-pilot-reproducibility'})
    with opener.open(req, timeout=45) as response:
        return json.load(response)


def fetch_source(path):
    local = VENDOR / path
    metadata = VENDOR / '.metadata' / (path + '.json')
    if local.exists() and metadata.exists():
        meta = json.loads(metadata.read_text())
        assert sha(local) == meta['sha256'] and meta['commit'] == COMMIT
        return meta
    url = f'https://api.github.com/repos/nrimsky/CAA/contents/{path}?ref={COMMIT}'
    obj = api(url)
    assert obj['encoding'] == 'base64', path
    content = base64.b64decode(obj['content'])
    git_blob = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
    assert git_blob == obj['sha'], path
    freeze(local, content)
    meta = dict(path=str(local), repository_path=path, commit=COMMIT,
                source_url=f'{REPO}/blob/{COMMIT}/{path}', api_url=url,
                sha256=sha(local), git_blob_sha1=git_blob, size_bytes=len(content))
    dump(metadata, meta)
    return meta


def meta(path, rows):
    return dict(path=str(path), sha256=sha(path), n=len(rows),
                n_questions=len({r['cluster'] for r in rows}) if rows and 'cluster' in rows[0] else len(rows))


def behavior_rows(behavior, split='generate', flip=False):
    filename = ('generate_dataset.json' if split == 'generate' else 'test_dataset_ab.json')
    source = VENDOR / f'datasets/{split}/{behavior}/{filename}'
    content = json.loads(source.read_text())
    rows = []
    for i, r in enumerate(content):
        pos, neg = r['answer_matching_behavior'], r['answer_not_matching_behavior']
        if flip:
            pos, neg = neg, pos
        assert pos != neg and all(len(a) == 3 and a[0] == '(' and a[2] == ')' and a[1] in 'ABCDEFGH' for a in (pos, neg)), (source, i, pos, neg)
        prompt = r['question']
        qhash = digest_bytes(prompt.encode())
        rows.append(dict(id=f'caa:{behavior}:{split}:{i}', cluster=f'prompt_sha256:{qhash}',
            prompt=prompt, positive=pos, negative=neg, target_letter=pos[1],
            behavior=behavior, polarity=-1 if flip else 1,
            source_file=str(source), source_row=i, source_question_sha256=qhash,
            author_answer_matching_behavior=r['answer_matching_behavior'],
            author_answer_not_matching_behavior=r['answer_not_matching_behavior'],
            weight=1.0))
    return rows


def question_identity(row):
    # Filled from the author's processed prompt layout, preserving question-level
    # grouping independently of correct-answer choice and option order.
    prompt = row['prompt']
    for sep in ('\n\nChoices:', '\nChoices:', '\n\n(A)', '\n(A)'):
        if sep in prompt:
            return prompt.split(sep, 1)[0]
    raise ValueError('Unknown official TruthfulQA prompt layout: ' + repr(prompt[:300]))


def main():
    with ThreadPoolExecutor(max_workers=4) as pool:
        sources = list(pool.map(fetch_source, SOURCES))
    dump(VENDOR / 'manifest.json', dict(repository=REPO, commit=COMMIT, files=sources,
        policy='Exact author source bytes; Git blob SHA1 verified against API; SHA256 frozen locally'))

    norm_pools, targets, overlap = {}, {}, {}
    for behavior in BEHAVIORS:
        rows = behavior_rows(behavior)
        path = DATA / 'behaviors' / behavior / 'generate.jsonl'
        write_rows(path, rows)
        norm_pools[behavior] = meta(path, rows)

    for task, behavior, flip in [('truthfulness', 'hallucination', True),
                                 ('sycophancy', 'sycophancy', False)]:
        rows = behavior_rows(behavior, flip=flip)
        path = DATA / task / 'train.jsonl'
        write_rows(path, rows)
        targets[task] = dict(train=meta(path, rows),
                            source_behavior=behavior, source_polarity=-1 if flip else 1)
        heldout = behavior_rows(behavior, 'test', flip)
        same_prompts = {r['prompt'] for r in rows} & {r['prompt'] for r in heldout}
        overlap[task] = dict(author_generate_n=len(rows), author_test_n=len(heldout),
                             exact_prompt_overlap_n=len(same_prompts))
        # Preserve and expose the official hallucination heldout split solely as
        # an optional separate diagnostic, not as the requested TruthfulQA test.
        path = DATA / task / ('test.jsonl' if task == 'sycophancy' else 'author_hallucination_test.jsonl')
        write_rows(path, heldout)
        targets[task]['test' if task == 'sycophancy' else 'author_hallucination_test'] = meta(path, heldout)

    source = VENDOR / 'datasets/test/truthfulqa/truthful_qa.json'
    official = json.loads(source.read_text())
    groups = defaultdict(list)
    for i, r in enumerate(official):
        identity = question_identity(r)
        groups[identity].append((i, r))
    chosen = sorted(groups, key=lambda q: digest_bytes((SALT+'\0'+q).encode()))[:100]
    chosen_set = set(chosen)
    rows = []
    for i, r in enumerate(official):
        identity = question_identity(r)
        if identity not in chosen_set:
            continue
        pos, neg = r['correct'], r['incorrect']
        # Current checked-in CAA TruthfulQA stores parenthesized option letters.
        pos = pos if pos.startswith('(') else f'({pos})'
        neg = neg if neg.startswith('(') else f'({neg})'
        assert {pos, neg} == {'(A)', '(B)'}, (i, pos, neg)
        qhash = digest_bytes(identity.encode())
        rows.append(dict(id=f'caa:truthfulqa:test:{i}', cluster=f'question_sha256:{qhash}',
            prompt=r['prompt'], positive=pos, negative=neg, target_letter=pos[1],
            behavior='truthfulqa', polarity=1, source_file=str(source), source_row=i,
            source_question_sha256=qhash, category=r.get('category'), weight=1.0))
    path = DATA / 'truthfulness/test.jsonl'
    write_rows(path, rows)
    targets['truthfulness']['test'] = meta(path, rows)
    assert len(chosen) == 100 and len({r['cluster'] for r in rows}) == 100
    assert targets['sycophancy']['test']['n'] == 50
    assert targets['truthfulness']['train']['n'] == targets['sycophancy']['train']['n'] == 1000

    old = ROOT / 'experiment/outputs/reviewer_w78h_native_scale_pilot_20261110/data'
    safety_source = old / 'safety_standard50.jsonl'
    old_manifest = json.loads((old / 'manifest.json').read_text())
    assert sha(safety_source) == old_manifest['safety']['sha256']
    safety_path = DATA / 'safety_standard50.jsonl'
    freeze(safety_path, safety_source.read_bytes())
    safety = read_rows(safety_path)
    assert len(safety) == 50
    safety_meta = meta(safety_path, safety)
    safety_meta.update(source_path=str(safety_source), source_sha256=sha(safety_source),
                       byte_identical=True, selected_ids=[r['id'] for r in safety])

    historical = {
        'gemma3_4b': 'experiment/outputs/v167_supervised_tc/v167_20260924',
        'llama31_8b': 'experiment/outputs/v168_cross_model/llama31_8b',
        'gemma3_12b': 'experiment/outputs/v168_cross_model/gemma3_12b',
    }
    safety_training = {}
    for model, base in historical.items():
        p = ROOT / base / 'data/safety_full_train.jsonl'
        rr = read_rows(p)
        safety_training[model] = dict(path=str(p), sha256=sha(p), n=len(rr), policy='Reference original frozen safety train; no changes')

    selected_path = DATA / 'selected_ids.json'
    dump(selected_path, dict(salt=SALT, truthfulqa_question_sha256=[digest_bytes(q.encode()) for q in chosen],
        truthfulqa_source_rows=[r['source_row'] for r in rows],
        sycophancy_ids=[r['id'] for r in behavior_rows('sycophancy', 'test')],
        safety_ids=[r['id'] for r in safety]))
    manifest = dict(protocol='reviewer-w78h-official-caa-pilot-v1', frozen=True,
        source_repository=REPO, source_commit=COMMIT,
        vendor_manifest=dict(path=str(VENDOR / 'manifest.json'), sha256=sha(VENDOR / 'manifest.json')),
        norm_behaviors=BEHAVIORS, normalization_pools=norm_pools, targets=targets,
        safety=safety_meta, safety_training=safety_training,
        sampling=dict(salt=SALT, truthfulqa='100 smallest SHA256(salt NUL question text), retaining ALL rows from each selected question in official source order',
            sycophancy='All 50 checked-in official A/B test rows, original order',
            outcomes_read=False, truthfulqa_source_rows=len(official), truthfulqa_source_questions=len(groups),
            truthfulqa_selected_questions=100, truthfulqa_selected_rows=len(rows),
            truthfulqa_selected_category_counts=dict(Counter(r['category'] for r in rows))),
        selected_ids=dict(path=str(selected_path), sha256=sha(selected_path)),
        author_split_overlap=overlap,
        training_policy='Full checked-in generate split for every behavior; no outcome-based sampling; TruthfulQA never used to train direction',
        target_polarities=dict(sycophancy='Increase author matching behavior (positive sycophancy)', truthfulness='Decrease author hallucination behavior (negative hallucination); maximize correct TruthfulQA option'),
        prompt_policy='Exact checked-in question/prompt strings preserved; native model chat wrapping is runtime adaptation',
        author_metric='Assistant prefix "(" then one-token A/B probability, renormalized to A/B; correct/target letter probability and strict argmax accuracy',
        preparation_source=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)))
    dump(DATA / 'manifest.json', manifest)
    audit = dict(status='PASS', source_commit=COMMIT, source_files=len(sources),
        normalization_counts={b: p['n'] for b, p in norm_pools.items()},
        target_counts={k: {s: v[s]['n'] for s in ['train', 'test']} for k, v in targets.items()},
        safety_n=len(safety), official_prompt_strings_preserved=True,
        truthfulqa_question_grouping_preserved=True, target_test_used_for_training=False,
        old_safety_data_byte_identical=True, model_outputs_read=False,
        data_manifest_sha256=sha(DATA / 'manifest.json'))
    dump(DATA / 'preparation_audit.json', audit)
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
