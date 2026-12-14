"""T-off teacher trajectories for the JSON-math STR experiment (no generation).

Stores final normalized hidden states, not top-k approximations. Training reconstructs
all-vocabulary teacher probabilities through the same frozen native projection.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import time
import torch

ROOT = Path('/home/hnyu/NeuroSep')
CODE = Path(__file__).resolve().parent
OUT = ROOT / 'experiment/outputs/reviewer2_joint_format_v2_20261111'
KL_POSITION_CAP = 128
GROUPS = ('A_off', 'B_off', 'B_on', 'R_off')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def atomic_torch(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp'); torch.save(value, tmp); tmp.replace(path)


def append(path, value):
    with Path(path).open('a') as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()


def import_local(name):
    spec = importlib.util.spec_from_file_location('joint_format_' + name, CODE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def binding():
    paths = [CODE / 'runtime.py', CODE / 'data.py', CODE / 'references.py',
             OUT / 'protocol_preflight.json', OUT / 'data/manifest.json']
    manifest = read(OUT / 'data/manifest.json')
    # Manifest provenance can point to v1; verify the local copied payloads.
    for name in ('A_train.jsonl', 'B_train.jsonl', 'A_dev.jsonl', 'B_dev.jsonl',
                 'replay_train_documents.jsonl', 'replay_dev_documents.jsonl'):
        path = OUT / 'data' / name
        assert sha(path) == manifest['files'][name], 'Frozen local data changed: ' + str(path)
        paths.append(path)
    return {str(p): sha(p) for p in paths}


def verify_binding(snapshot):
    for path, digest in snapshot.items():
        assert sha(path) == digest, 'Frozen source changed: ' + path


def select_positions(candidates, required=(), cap=KL_POSITION_CAP):
    """Keep final numeric tokens/EOS; spread the remainder deterministically."""
    candidates = sorted(set(map(int, candidates)))
    required = sorted(set(map(int, required)))
    assert candidates and set(required) <= set(candidates)
    if len(candidates) <= cap:
        return candidates
    # Last prediction is retained even when it is EOS rather than a number.
    must = sorted(set(required + [candidates[-1]]))
    assert len(must) <= cap, 'Final-answer tokens exceed declared KL budget'
    rest = [p for p in candidates if p not in set(must)]
    k = cap - len(must)
    chosen = [] if not k else ([rest[len(rest) // 2]] if k == 1 else
             [rest[(i * (len(rest) - 1)) // (k - 1)] for i in range(k)])
    result = sorted(set(must + chosen))
    assert len(result) == cap and set(required) <= set(result)
    return result


def mask_positions(batch, key):
    mask = batch[key]
    assert mask.ndim == 2 and mask.shape[0] == 1
    return mask[0].nonzero(as_tuple=False).flatten().cpu().tolist()


def one_boundary(batch):
    b = batch['boundaries']
    return int(b[0])


def token_batch(tokens, boundary):
    ids = torch.as_tensor(tokens, dtype=torch.long, device='cuda')[None]
    return {'ids': ids, 'att': torch.ones_like(ids), 'boundaries': [int(boundary)]}


def replay_entries(tokenizer, split):
    source = OUT / 'data' / f'replay_{split}_documents.jsonl'
    docs = rows(source)
    expected = 256 if split == 'train' else 64
    assert len(docs) == expected
    result = []
    for row in docs:
        tokens = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': row['prompt']},
             {'role': 'assistant', 'content': row['response']}],
            tokenize=True, add_generation_prompt=False, return_dict=False)
        assert isinstance(tokens, list) and len(tokens) >= 2
        # Non-overlapping document-local chunks; one-token tail overlaps one
        # preceding token so it still contributes its final token prediction.
        for offset in range(0, len(tokens), 256):
            seq = tokens[offset:offset + 256]
            overlap = len(seq) == 1
            start = offset - 1 if overlap else offset
            if overlap:
                seq = tokens[start:offset + 1]
            assert 2 <= len(seq) <= 256
            result.append({'id': f"{row['id']}:segment:{offset:06d}",
                           'item_id': row['id'], 'tokens': seq, 'boundary': 0,
                           'source_offset': start, 'source_end': offset + len(tokens[offset:offset+256]),
                           'one_token_tail_overlap': overlap, 'source_document_tokens': len(tokens),
                           'source_document_sha256': hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()})
    return result


def entries_for(rt, dm, session, group, split):
    if group == 'R_off':
        for row in replay_entries(session.t, split):
            candidates = list(range(len(row['tokens']) - 1))
            yield row, token_batch(row['tokens'], 0), candidates, [candidates[-1]]
        return
    letter = group[0]
    answer_key = 'gold_json' if group == 'B_on' else 'gold_plain'
    for row in dm.load_split(f'{letter}_{split}'):
        batch = rt.build_trajectory(session.t, [row], prompt_key='plain_prompt', answer_key=answer_key)
        mask_key = 'content_mask' if group == 'B_on' else 'answer_mask'
        candidates = mask_positions(batch, mask_key)
        required = mask_positions(batch, 'final_answer_mask')
        assert set(required) <= set(candidates), 'Numeric answer mask must be contained in KL candidate mask'
        att = batch['att'][0].bool()
        assert bool(att.all()), 'Single trajectory must have no left padding'
        yield {'id': row['id'], 'item_id': row['id'], 'tokens': batch['ids'][0].cpu().tolist(),
               'boundary': one_boundary(batch), 'answer_key': answer_key,
               'source_row_sha256': hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()}, batch, candidates, required


@torch.inference_mode()
def build(rt, dm, session, group, split, sources):
    dest = OUT / 'references' / f'{group}_{split}'
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / 'complete.json'
    if marker.exists():
        old = read(marker); assert old['source_binding'] == sources
        assert sha(dest / 'index.jsonl') == old['index_sha256']
        print(f'Already complete {group}/{split}: {old["n_sequences"]}', flush=True)
        return old
    index = dest / 'index.jsonl'
    existing = rows(index) if index.exists() else []
    started = time.monotonic(); n = 0; documents = set(); selected_total = candidate_total = 0
    for i, (row, batch, candidates, required) in enumerate(entries_for(rt, dm, session, group, split)):
        positions = select_positions(candidates, required)
        n += 1; documents.add(row['item_id']); selected_total += len(positions); candidate_total += len(candidates)
        if i < len(existing):
            prior = existing[i]; assert prior['id'] == row['id'] and prior['positions'] == positions
            assert prior['boundary'] == row['boundary']
            assert prior['tokens_sha256'] == tensor_sha(torch.tensor(row['tokens'], dtype=torch.long))
            source_key = 'source_document_sha256' if group == 'R_off' else 'source_row_sha256'
            assert prior[source_key] == row[source_key], 'Cached source content changed'
            assert prior['candidate_positions'] == candidates
            assert prior['required_final_answer_positions'] == required
            assert sha(prior['path']) == prior['sha256']
            continue
        session.c.vector = None
        hidden = rt.forward_hidden(session, batch, layer='final')[0, positions].detach().cpu()
        assert torch.isfinite(hidden).all() and hidden.shape[0] == len(positions)
        payload = {'teacher_hidden': hidden, 'tokens': torch.tensor(row['tokens'], dtype=torch.long),
                   'positions': torch.tensor(positions, dtype=torch.long), 'boundary': row['boundary']}
        path = dest / f'{i:05d}.pt'; atomic_torch(path, payload)
        record = {k: v for k, v in row.items() if k != 'tokens'}
        record.update(path=str(path), sha256=sha(path), positions=positions,
                      candidate_positions=candidates, required_final_answer_positions=required,
                      n_predictions=len(positions), n_candidate_predictions=len(candidates),
                      n_tokens=len(row['tokens']), tokens_sha256=tensor_sha(payload['tokens']),
                      hidden_sha256=tensor_sha(hidden), hidden_dtype=str(hidden.dtype), hidden_size=hidden.shape[-1])
        append(index, record)
        if (i + 1) % 32 == 0:
            print(json.dumps({'group': group, 'split': split, 'completed': i + 1,
                              'seconds': time.monotonic() - started}), flush=True)
    assert len(existing) <= n and len(rows(index)) == n
    verify_binding(sources)
    value = {'complete': True, 'group': group, 'split': split, 'teacher': 'T-off',
             'n_sequences': n, 'n_original_requests': len(documents),
             'selected_prediction_tokens': selected_total, 'candidate_prediction_tokens': candidate_total,
             'max_KL_positions_per_trajectory': KL_POSITION_CAP,
             'selection': 'all if <=128; otherwise force final numeric tokens and final candidate, evenly sample remainder',
             'trajectory_truncated': False, 'teacher_generated_outputs': False,
             'hidden_representation': 'native final post-normalization hidden; native full-vocabulary projection reconstructed during training',
             'full_vocab_logits_cached': False, 'top_k_approximation': False,
             'source_binding': sources, 'index_sha256': sha(index),
             'seconds_this_invocation': time.monotonic() - started}
    dump(marker, value); return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', choices=['all', *GROUPS], default='all')
    parser.add_argument('--split', choices=['all', 'train', 'dev'], default='all')
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in [str(x) for x in range(8)]
    torch.set_num_threads(4); torch.manual_seed(42)
    rt = import_local('runtime'); dm = import_local('data'); sources = binding()
    session = rt.load_model('T', seed=42, trainable=False)
    assert all(not p.requires_grad for p in session.m.parameters())
    results = []
    for group in GROUPS if args.group == 'all' else [args.group]:
        for split in ('train', 'dev') if args.split == 'all' else [args.split]:
            results.append(build(rt, dm, session, group, split, sources))
    session.c.close()
    if args.group == 'all' and args.split == 'all':
        dump(OUT / 'references/complete.json', {'complete': True, 'source_binding': sources,
             'groups': {f'{r["group"]}_{r["split"]}': r['n_sequences'] for r in results},
             'group_markers': {f'{r["group"]}_{r["split"]}': sha(OUT / 'references' / f'{r["group"]}_{r["split"]}' / 'complete.json') for r in results}})


if __name__ == '__main__':
    main()
