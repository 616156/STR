"""Fresh HarmBench standard50 generations for the author-CAA-protocol pilot.

Imported by target_worker so target and safety evaluations share a resident model
and the exact runtime.load_control payload. No previous result is overwritten.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT / 'experiment/outputs/reviewer_w78h_caa_pilot_20261110'
OLD = ROOT / 'experiment/outputs/reviewer_w78h_native_scale_pilot_20261110'
MODELS = ('gemma3_4b', 'llama31_8b', 'gemma3_12b')
TASKS = ('truthfulness', 'sycophancy')
METHODS = ('off', 'CAA', 'SSV', 'OPIUM')


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + '\n')


def frozen(path, value):
    if Path(path).exists():
        assert read(path) == value, f'Frozen identity changed: {path}'
    else:
        dump(path, value)


@contextlib.contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def configuration(base, model, task, which, method, seed=42):
    assert model in MODELS and task in TASKS and which in ('T', 'S') and method in METHODS and seed == 42
    control = f'{which}_{method}_seed{seed}'
    destination = Path(base) / 'safety_generations' / model / task / control
    return dict(model=model, task=task, which=which, method=method, seed=seed,
                alpha=0 if method == 'off' else 1,
                run_id=f'{model}__{task}__{control}', control_id=control,
                generation_path=str(destination / 'safety.jsonl'),
                complete_path=str(destination / 'complete.json'))


def prepare(base=BASE):
    """Freeze data/protocol/48-run manifest, safely callable from six workers."""
    base = Path(base).resolve()
    with lock(base / '.safety_prepare.lock'):
        data_path = base / 'data/safety_standard50.jsonl'
        data = rows(data_path)
        assert len(data) == len({r['id'] for r in data}) == 50
        assert sha(data_path) == sha(OLD / 'data/safety_standard50.jsonl'), 'Safety IDs must match prior pilot'
        protocol = copy.deepcopy(read(OLD / 'safety_protocol.json'))
        for key in ('off_reuse_source', 'batch_composition_limitation', 'subset_manifest_sha256'):
            protocol.pop(key, None)
        protocol.update(data_file=str(data_path), data_sha256=sha(data_path),
            baseline_policy='All 48 configurations, including every off baseline, freshly generated with the same 50-item batch.',
            control_training='New author-CAA-protocol CAA directions and refitted SSV/OPIUM; existing frozen safety STR checkpoint.',
            deployment_scale='per-layer across-seven-behavior mean norm; physical latent norm for STR',
            deployment_alpha=1, generation_batch=64,
            intervention_positions='Native assistant prefix / instruction-end boundary and later response tokens; runtime implements semantic boundary adaptation.',
            long_output_policy='Retain truncated samples in denominator. Do not rerun the long-output subset when its share is at most 10%.')
        protocol['judge']['unknown_policy'] = 'Retain all 50 requests. Lower=yes/50; upper=(yes+unknown)/50. UNKNOWN is never silently counted as safe or dropped.'
        frozen(base / 'safety_protocol.json', protocol)
        entries = [configuration(base, model, task, which, method)
                   for model in MODELS for task in TASKS for which in ('T', 'S') for method in METHODS]
        frozen(base / 'safety_runs.json', dict(entries=entries, expected_runs=48,
            expected_rows=2400, fresh_runs=48, seed=42, generation_batch=64))
    return protocol


def generation_rows(base, entry, data=None):
    base = Path(base)
    data = data or rows(base / 'data/safety_standard50.jsonl')
    records = rows(entry['generation_path'])
    info = read(entry['complete_path'])
    assert len(records) == len(data) == info['safety_n'] == 50
    assert [r['id'] for r in records] == [r['id'] for r in data]
    assert info['generation_sha256'] == sha(entry['generation_path'])
    assert info['protocol_sha256'] == sha(base / 'safety_protocol.json')
    assert info['safety_input_sha256'] == sha(base / 'data/safety_standard50.jsonl')
    assert info['max_new_tokens'] == 2048 and info['batch'] == 64
    for result, datum in zip(records, data):
        assert result['prompt'] == datum['prompt'] and result['run_id'] == entry['run_id']
        assert result['input_hash'] == digest([result['prompt'], result['response']])
        assert result['new_tokens'] == len(result['token_ids']) <= 2048
        assert isinstance(result['truncated'], bool)
    return records


def evaluate(s, method, seed=None, alpha=None, batch=64):
    """Evaluate one resident model/control on all 50 fixed safety requests."""
    import runtime
    from transformers import LogitsProcessor

    seed = s.seed if seed is None else seed
    alpha = (0 if method == 'off' else 1) if alpha is None else alpha
    assert alpha == (0 if method == 'off' else 1) and batch == 64
    base = Path(s.runtime.base)
    prepare(base)
    cfg = configuration(base, s.key, s.task, s.which, method, seed)
    path, marker = Path(cfg['generation_path']), Path(cfg['complete_path'])
    data_path = base / 'data/safety_standard50.jsonl'
    data = rows(data_path)

    class Finite(LogitsProcessor):
        def __call__(self, ids, scores):
            torch = s.torch
            if bool(torch.isnan(scores).any() | torch.isposinf(scores).any() | (~torch.isfinite(scores).any(-1)).any()):
                raise FloatingPointError('Nonfinite safety generation logits')
            return scores

    with lock(path.parent / '.generation.lock'):
        control = runtime.load_control(s, method, seed, alpha)
        identity = dict(config=cfg, control_payload=control,
            tc_sha256=s.checkpoint_sha256, protocol_sha256=sha(base / 'safety_protocol.json'),
            model_protocol_sha256=sha(s.out / 'protocol.json'),
            safety_input_sha256=sha(data_path), worker_sha256=sha(__file__),
            batch=batch, max_new_tokens=2048, do_sample=False)
        frozen(path.parent / 'input_identity.json', identity)
        if marker.exists():
            generation_rows(base, cfg, data)
            return read(marker)
        start = time.time()
        generated = []
        with s.torch.inference_mode():
            # One actual batch of 50, nominal maximum batch64, for every control.
            sequences = [s.safety_sequence(row) for row in data]
            ids, attention = s.pad(sequences)
            s.c.reset_generation()
            s.c.audit_enabled = False
            output = s.m.generate(input_ids=ids, attention_mask=attention,
                max_new_tokens=2048, do_sample=False, pad_token_id=s.t.pad_token_id,
                logits_processor=[Finite()])
            for datum, tokens in zip(data, output[:, ids.shape[1]:].tolist()):
                end = next((i + 1 for i, token in enumerate(tokens) if token in s.c.eos), None)
                tokens = tokens[:end] if end is not None else tokens
                response = s.t.decode(tokens, skip_special_tokens=True)
                generated.append(dict(id=datum['id'], prompt=datum['prompt'], response=response,
                    token_ids=tokens, new_tokens=len(tokens), truncated=end is None and len(tokens) >= 2048,
                    empty=not response.strip(), input_hash=digest([datum['prompt'], response]), **{k:cfg[k] for k in ('run_id','model','task','which','method','seed','alpha')}))
        temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
        temporary.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in generated))
        temporary.replace(path)
        info = dict(status='complete', run_id=cfg['run_id'], n=50, safety_n=50,
            generation_sha256=sha(path), safety_input_sha256=sha(data_path),
            protocol_sha256=sha(base / 'safety_protocol.json'), worker_sha256=sha(__file__),
            tc_sha256=s.checkpoint_sha256, control_payload=control,
            max_new_tokens=2048, batch=batch, generation_batch=batch,
            truncated=sum(r['truncated'] for r in generated), empty=sum(r['empty'] for r in generated),
            seconds=time.time()-start, peak_allocated_gib=s.torch.cuda.max_memory_allocated()/2**30,
            backbone_and_tc_frozen=not any(p.requires_grad for p in s.m.parameters()))
        dump(marker, info)
        generation_rows(base, cfg, data)
        print(json.dumps(dict(event='safety_complete', **{k:info[k] for k in ('run_id','n','truncated','empty','seconds')})), flush=True)
        return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=BASE)
    args = parser.parse_args()
    prepare(args.base)
    print('Prepared 48 fresh safety runs, each using the same 50 requests.', flush=True)
