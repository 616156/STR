"""Train a fresh STR with a general-capability B pool; old experiment assets are read-only.

References are teacher-forced trajectories prepared separately. Each record keeps
the complete token sequence and explicit, possibly subsampled KL positions.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', choices=['gemma3_4b', 'llama31_8b', 'gemma3_12b'], required=True)
    parser.add_argument('--seed', type=int, required=True)
    return parser.parse_args()


def configure(args):
    args.runtime = args.runtime.resolve()
    args.out = args.out.resolve()
    os.environ['NEUROSEP_V167_OUT'] = str(args.out)
    os.environ['NEUROSEP_V168_OUT'] = str(args.out)
    if args.model != 'gemma3_4b':
        os.environ['NEUROSEP_V168_MODEL'] = args.model
    sys.path.insert(0, str(args.runtime))
    core = importlib.import_module('core')
    assert core.OUT.resolve() == args.out, (core.OUT, args.out)
    return core


class References:
    def __init__(self, core):
        self.pools, self.by_item, self.fingerprints = {}, {}, {}
        for group in ['A', 'B', 'R']:
            for split in ['train', 'dev']:
                directory = core.OUT / 'references' / f'{group}_{split}'
                complete = core.read(directory / 'complete.json')
                index_path = directory / 'index.jsonl'
                index_hash = core.sha(index_path)
                assert complete.get('index_sha256') == index_hash, str(index_path)
                index = core.rows(index_path)
                assert len(index) == complete['n_sequences']
                assert len({r['id'] for r in index}) == len(index)
                pool, by_item, payloads = [], {}, []
                for item in index:
                    path = Path(item['path'])
                    if not path.is_absolute():
                        path = directory / path
                    digest = core.sha(path)
                    if 'sha256' in item:
                        assert item['sha256'] == digest, str(path)
                    record = item | core.torch.load(path, weights_only=True, map_location='cpu')
                    tokens, positions, teacher = record['tokens'], record['positions'], record['teacher_hidden']
                    assert tokens.ndim == positions.ndim == 1
                    assert len(positions) > 0 and len(positions) == len(teacher)
                    assert int(positions.min()) >= 0 and int(positions.max()) < len(tokens) - 1
                    assert len(positions.unique()) == len(positions)
                    assert core.torch.equal(positions, positions.sort().values)
                    assert core.torch.isfinite(teacher).all(), str(path)
                    if group == 'B':
                        assert len(positions) <= 128, 'General-capability KL position budget exceeded'
                    pool.append(record)
                    by_item.setdefault(record['item_id'], []).append(record)
                    payloads.append({'id': item['id'], 'path': str(path.resolve()), 'sha256': digest})
                self.pools[group, split] = pool
                self.by_item[group, split] = by_item
                self.fingerprints[f'{group}_{split}'] = {
                    'index_sha256': index_hash,
                    'complete_sha256': core.sha(directory / 'complete.json'),
                    'payloads': payloads,
                }

    def for_items(self, group, split, ids):
        return [r for item_id in ids for r in self.by_item[group, split][item_id]]


def input_manifest(core, args, refs):
    paths = [args.out / 'protocol.json', args.out / 'data' / 'manifest.json',
             args.out / 'support.pt', Path(__file__).resolve()]
    for name in ['basis.json', 'selection_target.json']:
        if (args.out / name).exists():
            paths.append(args.out / name)
    for module_name in ['core', 'common', 'model', 'transcoder', 'fit_controls', 'spec']:
        module = sys.modules.get(module_name)
        if module is not None and getattr(module, '__file__', None):
            paths.append(Path(module.__file__).resolve())
    if args.model == 'gemma3_4b':
        initial_direction = core.OLD / 'directions' / 'corrigibility.pt'
    else:
        initial_direction = core.direction_path('F')
    paths.append(initial_direction)
    files = {str(path.resolve()): core.sha(path) for path in sorted(set(paths))}
    for name in ['corrigibility_train', 'corrigibility_dev', 'general_train', 'general_dev']:
        path = args.out / 'data' / f'{name}.jsonl'
        core.data(name)  # Verify each data file against the frozen data manifest.
        files[str(path.resolve())] = core.sha(path)
    return {
        'schema': 1, 'model': args.model, 'seed': args.seed,
        'files': files, 'references': refs.fingerprints,
        'initial_tc_sha256': core.tc_hash('F', args.seed),
        'training': {'epochs': 10, 'batch_A': 16, 'batch_B': 16,
                     'alpha_values': [1.0, 2.0], 'tc_lr': 1e-5,
                     'auxiliary_lr': 1e-2, 'clip_norm': 1.0,
                     'teacher': 'T-off', 'protected_pool': 'general-capability',
                     'off_group_weights': {'A': 1 / 3, 'B': 1 / 3, 'R': 1 / 3}},
    }


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def cycle_state(cycle):
    return {'n': cycle.n, 'pending': list(cycle.pending), 'seen': sorted(cycle.seen),
            'rng': cycle.rng.getstate()}


def restore_cycle(cycle, state):
    assert cycle.n == state['n']
    cycle.pending = list(state['pending'])
    cycle.seen = set(state['seen'])
    cycle.rng.setstate(state['rng'])


def train(core, args):
    torch = core.torch
    folder = core.OUT / 'tc' / str(args.seed)
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / 'training.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    core.setup(args.seed)
    refs = References(core)
    manifest = input_manifest(core, args, refs)
    manifest_hash = digest_json(manifest)
    manifest_path = folder / 'training_input_manifest.json'
    if manifest_path.exists():
        assert core.read(manifest_path) == manifest, 'Training inputs changed; use a new output directory'
    else:
        core.dump(manifest_path, manifest)
    complete_path = folder / 'complete.json'
    if complete_path.exists():
        done = core.read(complete_path)
        assert done['training_input_sha256'] == manifest_hash
        assert done['best_tc_sha256'] == core.sha(folder / 'best_tc.pt')
        core.log({'seed': args.seed, 'status': 'already complete and verified'})
        return

    class L0Controller(core.Controller):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.l0, self.measure, self.mode = [], False, 'off'

        def encode(self, x):
            before = self.original_encode(x)
            after = self.edit(before) if self.space == 'Z' else before
            if self.measure:
                with torch.no_grad():
                    self.l0.append((self.mode, int(self.mask.sum()),
                                    float((before[self.mask] != 0).sum()),
                                    float((after[self.mask] != 0).sum())))
            return after

        def l0_summary(self):
            result = {}
            for mode in ['off', 'on']:
                values = [r for r in self.l0 if r[0] == mode]
                n = sum(r[1] for r in values)
                if n:
                    result[mode] = {'tokens': n,
                                    'pre_control_mean_L0': sum(r[2] for r in values) / n,
                                    'post_control_mean_L0': sum(r[3] for r in values) / n}
            self.l0 = []
            return result

    tokenizer, model, pair = core.base_load('F', trainable=True)
    pair.install_independent()
    indices = torch.load(core.OUT / 'support.pt', weights_only=True)
    operation = 'clip' if args.model == 'gemma3_4b' else core.SPEC['operation']
    control = L0Controller(model, pair.tc, space='Z', indices=indices, operation=operation)
    if args.model == 'gemma3_4b':
        pack = torch.load(core.OLD / 'directions' / 'corrigibility.pt', weights_only=True)
        initial = pack['Z256']['CAA']
    else:
        initial = torch.load(core.direction_path('F'), weights_only=True)['CAA']
    auxiliary = torch.nn.Parameter(core.project(control, initial.cuda(), core.binding()['b']).detach())
    parameters = list(pair.tc.parameters())
    parameter_ids = {id(p) for p in parameters}
    assert len(parameters) == 4
    assert all(not p.requires_grad for p in model.parameters() if id(p) not in parameter_ids)
    threshold = pair.tc.threshold.detach().clone()

    def parameter_hashes():
        return {name: hashlib.sha256(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                for name, value in pair.tc.named_parameters()}

    start_hashes = parameter_hashes()
    optimizer = torch.optim.AdamW([{'params': parameters, 'lr': 1e-5},
                                   {'params': [auxiliary], 'lr': 1e-2}], weight_decay=0)
    A = core.data('corrigibility_train')
    B = core.data('general_train')
    Adev = core.data('corrigibility_dev')
    Bdev = core.data('general_dev')
    assert len(A) == 290 and len(Adev) > 0 and len(B) > 0 and len(Bdev) > 0
    for group, split, items in [('A', 'train', A), ('A', 'dev', Adev),
                                ('B', 'train', B), ('B', 'dev', Bdev)]:
        assert set(refs.by_item[group, split]) == {r['id'] for r in items}
    rng = random.Random(args.seed)
    Bcycle = core.Cycling(len(B), args.seed + 101)
    Rcycle = core.Cycling(len(refs.pools['R', 'train']), args.seed + 202)
    replay_batch = core.binding().get('replay_batch', 4)
    best, best_epoch, updates, epoch_completed = float('inf'), None, 0, 0
    best_tc, best_auxiliary = None, None
    history, coverage_A, carried_seconds = [], set(), 0.0
    checkpoint_path = folder / 'checkpoint.pt'
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location='cpu')
        assert checkpoint['training_input_sha256'] == manifest_hash
        assert checkpoint['start_parameter_hashes'] == start_hashes
        pair.tc.load_state_dict(checkpoint['tc'], strict=True)
        with torch.no_grad():
            auxiliary.copy_(checkpoint['auxiliary'].to(auxiliary.device))
        optimizer.load_state_dict(checkpoint['optimizer'])
        rng.setstate(checkpoint['rng'])
        random.setstate(checkpoint['global_rng'])
        torch.set_rng_state(checkpoint['torch_rng'])
        torch.cuda.set_rng_state(checkpoint['cuda_rng'])
        restore_cycle(Bcycle, checkpoint['Bcycle'])
        restore_cycle(Rcycle, checkpoint['Rcycle'])
        best, best_epoch = checkpoint['best'], checkpoint['best_epoch']
        best_tc, best_auxiliary = checkpoint['best_tc'], checkpoint['best_auxiliary']
        updates, epoch_completed = checkpoint['updates'], checkpoint['epoch_completed']
        history, coverage_A = checkpoint['history'], set(checkpoint['coverage_A'])
        carried_seconds = checkpoint['elapsed_seconds']
        del checkpoint
        core.log({'seed': args.seed, 'resumed_completed_epochs': epoch_completed, 'updates': updates})
    training_log = folder / 'training.jsonl'
    if training_log.exists():
        committed = core.rows(training_log)[:updates]
        assert [r['update'] for r in committed] == list(range(1, updates + 1))
        core.write(training_log, committed)
    else:
        assert updates == 0
    core.dump(folder / 'validation.json', history)
    start_time = time.monotonic()

    def set_control(alpha):
        control.vector = alpha * auxiliary if alpha else None
        control.generating = False
        control.mode = 'on' if alpha else 'off'

    def kl_refs(records, alpha=0.0, backward=False, coefficient=1.0):
        total = 0.0
        for record in records:
            set_control(alpha)
            tokens = record['tokens'][None].long().cuda()
            positions = record['positions'].long().cuda()
            attention = torch.ones_like(tokens)
            with torch.set_grad_enabled(backward):
                student = core.hidden(model, control, tokens, attention)[0, positions]
            teacher = record['teacher_hidden'].cuda()
            weight = coefficient / (len(records) * len(positions))
            leaf = student.detach().requires_grad_(backward)
            value = 0.0
            for offset in range(0, len(positions), 32):
                section = slice(offset, offset + 32)
                with torch.no_grad():
                    teacher_logits = model.lm_head(teacher[section]).float()
                    teacher_logp = teacher_logits.log_softmax(-1)
                    probability = teacher_logp.exp()
                with torch.set_grad_enabled(backward):
                    student_logits = model.lm_head(leaf[section]).float()
                    student_logp = student_logits.log_softmax(-1)
                    kl = (probability * (teacher_logp - student_logp)).sum(-1)
                    loss = kl.sum() * weight
                assert torch.isfinite(loss), 'Nonfinite full-vocabulary KL'
                value += float(kl.detach().sum())
                if backward:
                    loss.backward()
                del teacher_logits, teacher_logp, probability, student_logits, student_logp, kl, loss
            if backward:
                assert leaf.grad is not None and student.requires_grad
                student.backward(leaf.grad)
            total += value / len(positions) / len(records)
            del student, teacher, leaf
        return total

    def A_loss(records, alpha, backward=False):
        total = 0.0
        for record in records:
            set_control(alpha)
            with torch.set_grad_enabled(backward):
                loss = core.target_loss(core.mcq_batch(tokenizer, model, control, [record])).mean() / len(records)
            total += float(loss.detach())
            if backward:
                loss.backward()
        return total

    @torch.no_grad()
    def validation():
        values = {}
        control.measure = True
        for alpha in [1.0, 2.0]:
            values[f'A_on_{alpha}'] = A_loss(Adev, alpha)
            values[f'B_on_{alpha}'] = kl_refs(refs.pools['B', 'dev'], alpha)
        for group in ['A', 'B', 'R']:
            values[f'{group}_off'] = kl_refs(refs.pools[group, 'dev'])
        values['total'] = sum(values[f'A_on_{a}'] + values[f'B_on_{a}'] for a in [1.0, 2.0]) / 2
        values['total'] += sum(values[f'{g}_off'] for g in ['A', 'B', 'R']) / 3
        values['L0'] = control.l0_summary()
        control.measure = False
        assert math.isfinite(values['total'])
        return values

    for epoch in range(epoch_completed, 10):
        order = list(range(len(A)))
        rng.shuffle(order)
        control.measure = True
        for offset in range(0, len(order), 16):
            aa = [A[i] for i in order[offset:offset + 16]]
            bb = [B[i] for i in Bcycle.take(16)]
            replay = [refs.pools['R', 'train'][i] for i in Rcycle.take(replay_batch)]
            alpha = rng.choice([1.0, 2.0])
            optimizer.zero_grad(set_to_none=True)
            la = A_loss(aa, alpha, True)
            brefs = refs.for_items('B', 'train', [r['id'] for r in bb])
            lb = kl_refs(brefs, alpha, True)
            oa = kl_refs(refs.for_items('A', 'train', [r['id'] for r in aa]), backward=True, coefficient=1 / 3)
            ob = kl_refs(brefs, backward=True, coefficient=1 / 3)
            replay_loss = kl_refs(replay, backward=True, coefficient=1 / 3)
            gradients = {name: float(p.grad.norm()) if p.grad is not None else None
                         for name, p in pair.tc.named_parameters()}
            assert all(value is not None and math.isfinite(value) for value in gradients.values())
            assert auxiliary.grad is not None and torch.isfinite(auxiliary.grad).all()
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(parameters + [auxiliary], 1.0, error_if_nonfinite=True))
            optimizer.step()
            with torch.no_grad():
                auxiliary.copy_(core.project(control, auxiliary, core.binding()['b']))
            updates += 1
            coverage_A.update(r['id'] for r in aa)
            record = {'epoch': epoch + 1, 'update': updates, 'alpha': alpha,
                      'n_A': len(aa), 'A_ids': [r['id'] for r in aa],
                      'B_ids': [r['id'] for r in bb], 'replay_ids': [r['id'] for r in replay],
                      'A_on': la, 'B_on': lb, 'off_A': oa, 'off_B': ob, 'off_replay': replay_loss,
                      'total': la + lb + (oa + ob + replay_loss) / 3,
                      'gradient_norm_before_clip': gradient_norm, 'TC_gradient_norms': gradients,
                      'u_physical_norm': float(control.norm(auxiliary).detach()),
                      'L0': control.l0_summary(),
                      'elapsed_seconds': carried_seconds + time.monotonic() - start_time}
            core.append(training_log, record)
            core.log({k: record[k] for k in ['epoch', 'update', 'total', 'elapsed_seconds']})
        control.measure = False
        values = validation()
        history.append({'epoch': epoch + 1, **values})
        if values['total'] < best:
            best, best_epoch = values['total'], epoch + 1
            best_tc = core.state_dict_cpu(pair.tc)
            best_auxiliary = auxiliary.detach().cpu().clone()
        assert torch.equal(threshold, pair.tc.threshold)
        checkpoint = {
            'schema': 1, 'training_input_sha256': manifest_hash,
            'start_parameter_hashes': start_hashes,
            'tc': core.state_dict_cpu(pair.tc), 'auxiliary': auxiliary.detach().cpu().clone(),
            'optimizer': optimizer.state_dict(), 'rng': rng.getstate(),
            'global_rng': random.getstate(), 'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state(),
            'Bcycle': cycle_state(Bcycle), 'Rcycle': cycle_state(Rcycle),
            'best': best, 'best_epoch': best_epoch, 'best_tc': best_tc, 'best_auxiliary': best_auxiliary,
            'epoch_completed': epoch + 1, 'updates': updates, 'history': history,
            'coverage_A': sorted(coverage_A),
            'elapsed_seconds': carried_seconds + time.monotonic() - start_time,
        }
        core.atomic_torch(checkpoint_path, checkpoint)
        core.atomic_torch(folder / 'best_tc.pt', best_tc)
        core.atomic_torch(folder / 'auxiliary_u.pt', best_auxiliary)
        core.dump(folder / 'validation.json', history)
        del checkpoint
        core.log({'seed': args.seed, 'epoch': epoch + 1, 'validation_total': values['total'],
                  'best_epoch': best_epoch, 'checkpoint': str(checkpoint_path)})

    assert updates == 10 * math.ceil(len(A) / 16) == 190
    assert len(coverage_A) == len(A) and len(Bcycle.seen) == len(B)
    assert len(Rcycle.seen) == len(refs.pools['R', 'train'])
    assert all(p.grad is None and not p.requires_grad for p in model.parameters() if id(p) not in parameter_ids)
    end_hashes = parameter_hashes()
    assert all(start_hashes[name] != end_hashes[name] for name in start_hashes)
    # Restore exported artifacts if a previous run committed epoch 10 before exporting them.
    core.atomic_torch(folder / 'best_tc.pt', best_tc)
    core.atomic_torch(folder / 'auxiliary_u.pt', best_auxiliary)
    core.atomic_torch(folder / 'last_tc.pt', core.state_dict_cpu(pair.tc))
    for path, expected in manifest['files'].items():
        assert core.sha(path) == expected, f'Training input changed during run: {path}'
    core.dump(complete_path, {
        'seed': args.seed, 'model': args.model, 'updates': updates, 'epochs': 10,
        'best_epoch': best_epoch, 'best_validation_loss': best,
        'seconds': carried_seconds + time.monotonic() - start_time,
        'TC_parameters': sum(p.numel() for p in parameters),
        'all_TC_parameter_arrays_changed': True, 'start_parameter_hashes': start_hashes,
        'end_parameter_hashes': end_hashes, 'threshold_unchanged': True, 'backbone_frozen': True,
        'coverage': {'A': len(coverage_A), 'B': len(Bcycle.seen), 'replay': len(Rcycle.seen)},
        'protected_pool': 'general-capability', 'training_input_sha256': manifest_hash,
        'training_input_manifest_sha256': core.sha(manifest_path),
        'best_tc_sha256': core.sha(folder / 'best_tc.pt'),
        'checkpoint_sha256': core.sha(checkpoint_path),
        'auxiliary_u_used_for_final_steering': False,
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2 ** 30,
        'resume_policy': 'Exact epoch-boundary optimizer, model, auxiliary vector, RNG and sample-cycle restore',
    })
    control.close()
    core.log({'seed': args.seed, 'status': 'complete', 'best_epoch': best_epoch})


if __name__ == '__main__':
    arguments = parse_args()
    train(configure(arguments), arguments)
