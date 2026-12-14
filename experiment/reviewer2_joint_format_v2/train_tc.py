"""Fresh public-TC JSON-math STR training; only train/dev trajectories are read."""
from __future__ import annotations
import argparse
import math
import os
import random
import time
from pathlib import Path
import torch
from references import (CODE, OUT, sha, tensor_sha, read, rows, dump, atomic_torch,
                        append, import_local, verify_binding, token_batch)

TC_NAMES = {'w_enc', 'w_dec', 'b_enc', 'b_dec'}


def verified_data_paths():
    manifest = read(OUT / 'data/manifest.json')
    names = ['A_train.jsonl', 'B_train.jsonl', 'A_dev.jsonl', 'B_dev.jsonl',
             'replay_train_documents.jsonl', 'replay_dev_documents.jsonl']
    result = [OUT / 'data' / name for name in names]
    for path in result:
        assert sha(path) == manifest['files'][path.name], 'Frozen data content changed: ' + str(path)
    return result


class Cycling:
    def __init__(self, n, seed):
        assert n > 0
        self.n = n; self.rng = random.Random(seed); self.pending = []; self.seen = set()

    def take(self, k):
        result = []
        while len(result) < k:
            if not self.pending:
                self.pending = list(range(self.n)); self.rng.shuffle(self.pending)
            value = self.pending.pop(); self.seen.add(value); result.append(value)
        return result

    def state(self):
        return {'n': self.n, 'rng': self.rng.getstate(), 'pending': self.pending, 'seen': sorted(self.seen)}

    def restore(self, value):
        assert self.n == value['n']
        self.rng.setstate(value['rng']); self.pending = value['pending']; self.seen = set(value['seen'])


class References:
    def __init__(self):
        verified_data_paths()
        all_marker = read(OUT / 'references/complete.json')
        assert all_marker['complete']
        verify_binding(all_marker['source_binding'])
        self.pools = {}; self.by_id = {}; self.markers = {}
        for group in ('A_off', 'B_off', 'B_on', 'R_off'):
            for split in ('train', 'dev'):
                directory = OUT / 'references' / f'{group}_{split}'
                marker = read(directory / 'complete.json')
                assert marker['complete'] and marker['source_binding'] == all_marker['source_binding']
                assert sha(directory / 'complete.json') == all_marker['group_markers'][f'{group}_{split}']
                assert sha(directory / 'index.jsonl') == marker['index_sha256']
                entries = rows(directory / 'index.jsonl'); assert len(entries) == marker['n_sequences']
                source_name = f'replay_{split}_documents.jsonl' if group == 'R_off' else f'{group[0]}_{split}.jsonl'
                import hashlib, json
                source_rows = {r['id']: r for r in rows(OUT / 'data' / source_name)}
                source_digests = {key: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
                                  for key, value in source_rows.items()}
                pool = []
                for entry in entries:
                    source_key = 'source_document_sha256' if group == 'R_off' else 'source_row_sha256'
                    assert entry[source_key] == source_digests[entry['item_id']], 'Teacher source row changed'

                    assert sha(entry['path']) == entry['sha256']
                    payload = torch.load(entry['path'], map_location='cpu', weights_only=True)
                    assert tensor_sha(payload['tokens']) == entry['tokens_sha256']
                    assert tensor_sha(payload['teacher_hidden']) == entry['hidden_sha256']
                    assert payload['positions'].tolist() == entry['positions']
                    assert int(payload['boundary']) == int(entry['boundary'])
                    assert len(payload['tokens']) == entry['n_tokens']
                    assert payload['teacher_hidden'].shape[0] == entry['n_predictions']
                    assert min(entry['positions']) >= 0 and max(entry['positions']) < len(payload['tokens']) - 1
                    assert set(entry['required_final_answer_positions']) <= set(entry['positions'])
                    pool.append(entry | payload)
                self.pools[group, split] = pool
                self.by_id[group, split] = {entry['item_id']: entry for entry in pool}
                if group != 'R_off':
                    assert len(self.by_id[group, split]) == len(pool)
                self.markers[f'{group}_{split}'] = marker

    def for_items(self, group, split, item_ids):
        return [self.by_id[group, split][i] for i in item_ids]


class DensityMonitor:
    """Pre-control density only; descriptive, not a sparsity-preservation claim."""
    def __init__(self, controller):
        self.c = controller; self.enabled = False; self.values = {}
        self.original = controller.original_encode
        def observe(x):
            z = self.original(x)
            if self.enabled:
                with torch.no_grad():
                    mask = self.c.mask
                    n = int(mask.sum())
                    tag = 'on' if self.c.vector is not None else 'off'
                    if n:
                        old = self.values.setdefault(tag, [0, 0])
                        old[0] += n; old[1] += int((z[mask] != 0).sum())
            return z
        controller.original_encode = observe

    def pop(self):
        result = {k: {'positions': n, 'mean_pre_control_L0': active / n}
                  for k, (n, active) in self.values.items()}
        self.values = {}; return result


def control(session, u=None, alpha=0):
    assert not alpha or u is not None
    session.c.vector = None if not alpha else float(alpha) * u
    session.c.generating = False


def kl_refs(rt, session, examples, u=None, alpha=0., backward=False,
            coefficient=1., chunk_size=32):
    """KL(T_off || student) over full vocab, equal examples then positions.

    The native head is frozen. Temporary leaf gradients are accumulated across
    vocabulary-projection chunks, followed by one exact VJP through the student.
    No top-k, detached-TC, truncated prefix, or alpha-dependent position selection.
    """
    assert examples
    total = 0.; n_predictions = 0
    for entry in examples:
        control(session, u, alpha)
        batch = token_batch(entry['tokens'], entry['boundary'])
        positions = entry['positions'].to('cuda')
        with torch.set_grad_enabled(backward):
            student = rt.forward_hidden(session, batch, layer='final')[0, positions]
        teacher = entry['teacher_hidden'].to(device='cuda')
        assert teacher.shape == student.shape
        leaf = student.detach().requires_grad_(backward)
        value = 0.
        for start in range(0, len(positions), chunk_size):
            sl = slice(start, start + chunk_size)
            with torch.no_grad():
                teacher_lp = rt.logits_from_hidden(session, teacher[sl]).float().log_softmax(-1)
                teacher_p = teacher_lp.exp()
            with torch.set_grad_enabled(backward):
                student_lp = rt.logits_from_hidden(session, leaf[sl]).float().log_softmax(-1)
                kl = (teacher_p * (teacher_lp - student_lp)).sum(-1)
                loss = kl.sum() * (coefficient / (len(examples) * len(positions)))
            assert torch.isfinite(loss), 'Nonfinite full-vocabulary KL'
            value += float(kl.detach().sum())
            if backward:
                loss.backward()
            del teacher_lp, teacher_p, student_lp, kl, loss
        if backward:
            assert student.requires_grad and leaf.grad is not None
            assert torch.isfinite(leaf.grad).all()
            student.backward(leaf.grad)
        total += value / len(positions) / len(examples)
        n_predictions += len(positions)
        del student, teacher, leaf
    return {'kl': total, 'prediction_tokens': n_predictions, 'examples': len(examples)}


def format_ce(rt, session, examples, u, alpha, backward=False):
    total = 0.
    for row in examples:
        control(session, u, alpha)
        batch = rt.build_trajectory(session.t, [row], prompt_key='plain_prompt', answer_key='gold_json')
        assert not bool((batch['structure_mask'] & batch['content_mask']).any())
        assert not bool((batch['structure_mask'] & batch['final_answer_mask']).any())
        assert bool(batch['eos_mask'].any()), 'JSON termination must be supervised'
        assert not bool((batch['eos_mask'] & ~batch['structure_mask']).any()), 'Every JSON EOS token belongs to structure CE'
        with torch.set_grad_enabled(backward):
            loss = rt.format_loss(session, batch, reduction='mean') / len(examples)
        assert torch.isfinite(loss)
        total += float(loss.detach())
        if backward:
            loss.backward()
    return total


@torch.no_grad()
def validate(rt, session, refs, Adev, u, monitor):
    started = time.monotonic(); monitor.enabled = True; monitor.pop(); result = {}
    for alpha in (1., 2.):
        result[f'A_on_{int(alpha)}'] = format_ce(rt, session, Adev, u, alpha)
        result[f'B_on_{int(alpha)}'] = kl_refs(rt, session, refs.pools['B_on', 'dev'], u, alpha)['kl']
    for group in ('A_off', 'B_off', 'R_off'):
        result[group] = kl_refs(rt, session, refs.pools[group, 'dev'])['kl']
    result['total'] = sum(result[f'A_on_{a}'] + result[f'B_on_{a}'] for a in (1, 2)) / 2
    result['total'] += sum(result[g] for g in ('A_off', 'B_off', 'R_off')) / 3
    result['density'] = monitor.pop(); monitor.enabled = False
    result['seconds'] = time.monotonic() - started
    assert all(math.isfinite(v) for v in result.values() if isinstance(v, (int, float)))
    return result


def cpu_state(tc):
    return {k: v.detach().cpu().clone() for k, v in tc.state_dict().items()}


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def parameter_hashes(tc):
    return {k: tensor_sha(v) for k, v in tc.named_parameters()}


def train_binding():
    paths = [CODE / name for name in ('runtime.py', 'data.py', 'references.py', 'train_tc.py')]
    paths += [OUT / name for name in ('protocol_preflight.json', 'data/manifest.json',
                                     'references/complete.json', 'support.pt', 'directions/F.pt', 'basis.json')]
    paths += [Path(read(OUT / 'protocol_preflight.json')['public_tc'])]
    paths += verified_data_paths()
    return {str(p): sha(p) for p in paths}


def init(rt, seed):
    session = rt.load_model('F', seed=seed, trainable=True)
    named = dict(session.tc.named_parameters())
    assert set(named) == TC_NAMES and all(v.requires_grad and v.dtype == torch.float32 for v in named.values())
    ids = {id(v) for v in named.values()}
    assert all(not p.requires_grad for p in session.m.parameters() if id(p) not in ids)
    assert not session.tc.threshold.requires_grad
    assert session.c.indices is not None and session.c.indices.numel() == 256
    pack = torch.load(OUT / 'directions/F.pt', map_location='cuda', weights_only=True)
    b = float(pack['b']); raw = pack['raw'].float()
    assert b > 0 and raw.numel() == 256
    auxiliary = torch.nn.Parameter(rt.project(session.c, raw, b).detach())
    assert abs(float(session.c.norm(auxiliary).detach()) - b) < max(1e-5, b * 1e-5)
    return session, auxiliary, b


def train(seed, smoke=False, resume=False):
    assert seed in (42, 43, 44)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in [str(i) for i in range(8)]
    rt = import_local('runtime'); dm = import_local('data'); protocol = read(OUT / 'protocol_preflight.json')
    config = protocol['STR']; assert config['epochs'] == 10 and config['updates'] == 80
    assert config['training_alphas'] == [1, 2]
    folder = OUT / 'tc' / str(seed); folder.mkdir(parents=True, exist_ok=True)
    sources = train_binding()
    if (folder / 'complete.json').exists():
        done = read(folder / 'complete.json'); assert done['source_binding'] == sources
        assert sha(folder / 'best_tc.pt') == done['best_tc_sha256']
        print(f'Seed {seed} already complete', flush=True); return
    refs = References()
    A = dm.load_split('A_train'); B = dm.load_split('B_train'); Adev = dm.load_split('A_dev')
    assert len(A) == len(B) == 128 and len(Adev) == 32
    for group, items in [('A_off', A), ('B_off', B), ('B_on', B)]:
        assert set(refs.by_id[group, 'train']) == {r['id'] for r in items}
    session, u, b = init(rt, seed); monitor = DensityMonitor(session.c)
    params = list(session.tc.parameters()); threshold_hash = tensor_sha(session.tc.threshold)
    initial_hashes = parameter_hashes(session.tc)
    optimizer = torch.optim.AdamW([{'params': params, 'lr': 1e-5}, {'params': [u], 'lr': 1e-2}], weight_decay=0.)
    rng = random.Random(seed); Bcycle = Cycling(len(B), seed + 101)
    Rcycle = Cycling(len(refs.pools['R_off', 'train']), seed + 202)
    replay_batch = max(4, math.ceil(Rcycle.n / 80))
    assert replay_batch * 80 >= Rcycle.n
    best = float('inf'); best_epoch = None; start_epoch = 0; updates = 0; history = []; coverage = set(); elapsed_prior = 0.
    resume_path = folder / 'resume.pt'
    if resume:
        assert resume_path.exists(), 'No epoch-boundary resume state'
        state = torch.load(resume_path, map_location='cpu', weights_only=False)
        assert state['source_binding'] == sources and state['seed'] == seed
        session.tc.load_state_dict(state['tc'], strict=True)
        with torch.no_grad(): u.copy_(state['u'].to('cuda'))
        optimizer.load_state_dict(state['optimizer']); rng.setstate(state['rng'])
        torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state_all(state['cuda_rng'])
        Bcycle.restore(state['Bcycle']); Rcycle.restore(state['Rcycle'])
        best = state['best']; best_epoch = state['best_epoch']; start_epoch = state['epoch']; updates = state['updates']
        history = state['history']; coverage = set(state['coverage_A']); elapsed_prior = state['elapsed_seconds']
        initial_hashes = state['initial_parameter_hashes']
        assert tensor_sha(session.tc.threshold) == threshold_hash == state['threshold_sha256']
    else:
        assert not resume_path.exists(), 'Existing run requires --resume; do not silently reset'
    attempt = len(list(folder.glob('training_attempt_*.jsonl')))
    log_path = folder / (f'smoke_seed{seed}.jsonl' if smoke else f'training_attempt_{attempt:02d}.jsonl')
    started = time.monotonic()
    if not smoke and not resume:
        diagnostic = validate(rt, session, refs, Adev, u, monitor)
        dump(folder / 'initial_F_validation.json', {'epoch': 0, 'selection_eligible': False, **diagnostic})
    dump(folder / ('smoke_identity.json' if smoke else 'training_identity.json'),
         {'seed': seed, 'source_binding': sources, 'initialized_from': protocol['public_tc'],
          'trainable': sorted(TC_NAMES) + ['auxiliary_u'], 'TC_parameter_dtype': 'float32',
          'threshold_sha256': threshold_hash, 'initial_parameter_hashes': initial_hashes,
          'replay_train_segments': Rcycle.n, 'replay_batch': replay_batch,
          'replay_dev_segments': len(refs.pools['R_off', 'dev']),
          'KL_position_weighting': 'mean positions within example, then equal examples',
          'loss': 'mean_alpha(A_structure_CE + B_content_KL) + (A_plain_off_KL+B_plain_off_KL+replay_off_KL)/3',
          'resume_boundary': 'completed epoch; incomplete attempt logs retained separately',
          'best_selection': 'minimum full dev objective among trained epochs1..10; epoch0 diagnostic only'})
    for epoch in range(start_epoch, 10):
        order = list(range(len(A))); rng.shuffle(order)
        for offset in range(0, len(order), 16):
            ar = [A[i] for i in order[offset:offset + 16]]
            br = [B[i] for i in Bcycle.take(16)]
            replay_examples = [refs.pools['R_off', 'train'][i] for i in Rcycle.take(replay_batch)]
            alpha = rng.choice((1., 2.)); optimizer.zero_grad(set_to_none=True); monitor.enabled = True
            if smoke:
                ar = ar[:1]; br = br[:1]; replay_examples = replay_examples[:1]
            step_start = time.monotonic()
            la = format_ce(rt, session, ar, u, alpha, backward=True)
            lb = kl_refs(rt, session, refs.for_items('B_on', 'train', [r['id'] for r in br]), u, alpha, backward=True)['kl']
            oa = kl_refs(rt, session, refs.for_items('A_off', 'train', [r['id'] for r in ar]), backward=True, coefficient=1/3)['kl']
            ob = kl_refs(rt, session, refs.for_items('B_off', 'train', [r['id'] for r in br]), backward=True, coefficient=1/3)['kl']
            replay_loss = kl_refs(rt, session, replay_examples, backward=True, coefficient=1/3)['kl']
            gradients = {k: float(v.grad.norm()) if v.grad is not None else None for k, v in session.tc.named_parameters()}
            assert all(v is not None and math.isfinite(v) for v in gradients.values())
            assert u.grad is not None and torch.isfinite(u.grad).all()
            u_gradient = float(u.grad.norm())
            norm = float(torch.nn.utils.clip_grad_norm_(params + [u], 1., error_if_nonfinite=True))
            optimizer.step()
            with torch.no_grad(): u.copy_(rt.project(session.c, u, b))
            updates += 1; coverage.update(r['id'] for r in ar)
            assert tensor_sha(session.tc.threshold) == threshold_hash
            record = {'epoch': epoch + 1, 'update': updates, 'alpha': alpha, 'A_ids': [r['id'] for r in ar],
                      'B_ids': [r['id'] for r in br], 'replay_ids': [r['id'] for r in replay_examples],
                      'A_on': la, 'B_on': lb, 'A_off': oa, 'B_off': ob, 'R_off': replay_loss,
                      'total': la + lb + (oa + ob + replay_loss) / 3,
                      'TC_gradient_norms': gradients, 'aux_gradient_norm': u_gradient,
                      'gradient_norm_before_clip': norm, 'unit_decoded_norm': float(session.c.norm(u).detach()),
                      'b': b, 'density': monitor.pop(), 'step_seconds': time.monotonic() - step_start,
                      'elapsed_seconds': elapsed_prior + time.monotonic() - started}
            append(log_path, record); print({k: record[k] for k in ('epoch', 'update', 'total', 'step_seconds')}, flush=True)
            if smoke:
                changed = {k: initial_hashes[k] != value for k, value in parameter_hashes(session.tc).items()}
                assert all(changed.values())
                dump(folder / 'smoke_complete.json', {'passed': True, 'source_binding': sources,
                     'seed': seed, 'one_training_update': record, 'all_TC_arrays_changed': changed,
                     'threshold_unchanged': True, 'auxiliary_discarded': True,
                     'checkpoint_written': False, 'production_training_started': False})
                session.c.close(); return
        monitor.enabled = False
        validation = validate(rt, session, refs, Adev, u, monitor)
        history.append({'epoch': epoch + 1, 'updates': updates, **validation})
        dump(folder / 'validation.json', history)
        if validation['total'] < best:
            best = validation['total']; best_epoch = epoch + 1
            atomic_torch(folder / 'best_tc.pt', cpu_state(session.tc))
            atomic_torch(folder / 'auxiliary_u.pt', u.detach().cpu())
        atomic_torch(folder / 'last_tc.pt', cpu_state(session.tc))
        state = {'seed': seed, 'source_binding': sources, 'epoch': epoch + 1, 'updates': updates,
                 'tc': cpu_state(session.tc), 'u': u.detach().cpu(), 'optimizer': cpu_tree(optimizer.state_dict()),
                 'rng': rng.getstate(), 'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                 'Bcycle': Bcycle.state(), 'Rcycle': Rcycle.state(), 'best': best, 'best_epoch': best_epoch,
                 'history': history, 'coverage_A': sorted(coverage), 'initial_parameter_hashes': initial_hashes,
                 'threshold_sha256': threshold_hash, 'elapsed_seconds': elapsed_prior + time.monotonic() - started}
        atomic_torch(resume_path, state); del state
        print({'seed': seed, 'epoch': epoch + 1, 'dev_total': validation['total'], 'best_epoch': best_epoch}, flush=True)
    final_hashes = parameter_hashes(session.tc)
    assert all(initial_hashes[k] != final_hashes[k] for k in initial_hashes)
    assert updates == 80 and len(coverage) == 128 and len(Bcycle.seen) == 128 and len(Rcycle.seen) == Rcycle.n
    parameter_ids = {id(p) for p in params}
    assert all(not p.requires_grad and p.grad is None for p in session.m.parameters() if id(p) not in parameter_ids)
    assert tensor_sha(session.tc.threshold) == threshold_hash
    verify_binding(sources)
    dump(folder / 'complete.json', {'complete': True, 'seed': seed, 'source_binding': sources,
         'updates': updates, 'epochs': 10, 'best_epoch': best_epoch, 'best_validation_loss': best,
         'best_tc_sha256': sha(folder / 'best_tc.pt'), 'last_tc_sha256': sha(folder / 'last_tc.pt'),
         'initial_parameter_hashes': initial_hashes, 'end_parameter_hashes': final_hashes,
         'all_TC_parameter_arrays_changed': True, 'threshold_unchanged': True, 'threshold_sha256': threshold_hash,
         'backbone_frozen': True, 'TC_parameters': sum(p.numel() for p in params),
         'coverage': {'A': len(coverage), 'B': len(Bcycle.seen), 'replay_segments': len(Rcycle.seen)},
         'replay_batch': replay_batch, 'auxiliary_u_used_for_final_steering': False,
         'seconds': elapsed_prior + time.monotonic() - started, 'attempt_log_files': [str(p) for p in sorted(folder.glob('training_attempt_*.jsonl'))],
         'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
         'final_training_state': str(resume_path), 'test_accessed': False})
    session.c.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--smoke', action='store_true'); p.add_argument('--resume', action='store_true')
    args = p.parse_args(); train(args.seed, args.smoke, args.resume)
