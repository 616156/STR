"""Two-stage general-capability STR training, isolated from prior experiments.

Stage 1 calibrates public F to T-off. Stage 2 learns only 256 decoder rows,
anchored to the selected calibration checkpoint, with a fixed CAA direction.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import types

ROOT = Path('/home/hnyu/NeuroSep')
CODE = Path(__file__).resolve().parent
DEFAULT = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109'
CANONICAL = ('w_enc', 'w_dec', 'b_enc', 'b_dec', 'threshold')


def read(path):
    return json.loads(Path(path).read_text())


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def configure(args):
    args.out = args.out.resolve()
    args.runtime = args.runtime.resolve()
    args.experiment_root = args.experiment_root.resolve()
    args.baseline_gate = (args.baseline_gate or args.experiment_root / 'dev_answer_gate/runs/stage0_T/complete.json').resolve()
    os.environ.update(NEUROSEP_V168_OUT=str(args.out), NEUROSEP_V167_OUT=str(args.out), NEUROSEP_V168_MODEL='llama31_8b')
    sys.path.insert(0, str(args.runtime))
    core = importlib.import_module('core')
    assert core.OUT.resolve() == args.out and core.SPEC['family'] == 'llama'
    return core


def tensor_hash(value, torch):
    return hashlib.sha256(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def canonical_state(tc, torch):
    result = {}
    for name in CANONICAL:
        if name == 'w_dec' and hasattr(tc, 'decoder_rows'):
            value = tc.decoder_base.detach().cpu().clone()
            value.index_copy_(0, tc.decoder_support.cpu(), tc.decoder_rows.detach().cpu())
            result[name] = value
        else:
            result[name] = getattr(tc, name).detach().cpu().clone()
    return result


def install_sparse_decoder(tc, support, torch):
    """A single merged decoder matmul, exactly matching exported native weights."""
    assert not hasattr(tc, 'decoder_rows')
    for parameter in tc.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    base = tc.w_dec.detach()
    rows = base.index_select(0, support).clone()
    delattr(tc, 'w_dec')
    tc.register_buffer('decoder_base', base)
    tc.register_buffer('decoder_support', support.clone())
    tc.register_parameter('decoder_rows', torch.nn.Parameter(rows))

    class SparseDecoder(type(tc)):
        @property
        def w_dec(self):
            return self.decoder_base.index_copy(0, self.decoder_support, self.decoder_rows)

    tc.__class__ = SparseDecoder
    assert sum(p.numel() for p in tc.parameters() if p.requires_grad) == 256 * 4096
    return tc.decoder_rows


def cycle_state(cycle):
    return dict(n=cycle.n, pending=list(cycle.pending), seen=sorted(cycle.seen), rng=cycle.rng.getstate())


def restore_cycle(cycle, state):
    assert cycle.n == state['n']
    cycle.pending, cycle.seen = list(state['pending']), set(state['seen'])
    cycle.rng.setstate(state['rng'])


def capture_rng(torch):
    return dict(python=random.getstate(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def restore_rng(state, torch):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda'])


class References:
    def __init__(self, core):
        self.pools, self.by_item, self.fingerprints = {}, {}, {}
        for group in ('A', 'B', 'R'):
            for split in ('train', 'dev'):
                directory = core.OUT / 'references' / f'{group}_{split}'
                complete = core.read(directory / 'complete.json')
                index_path = directory / 'index.jsonl'
                assert complete['index_sha256'] == core.sha(index_path)
                index = core.rows(index_path)
                assert len(index) == complete['n_sequences'] and len({r['id'] for r in index}) == len(index)
                pool, by_item, fingerprints = [], {}, []
                for entry in index:
                    path = Path(entry['path'])
                    if not path.is_absolute():
                        path = directory / path
                    digest = core.sha(path)
                    if 'sha256' in entry:
                        assert entry['sha256'] == digest, path
                    record = entry | core.torch.load(path, weights_only=True, map_location='cpu')
                    tokens, positions, teacher = record['tokens'], record['positions'], record['teacher_hidden']
                    assert tokens.ndim == positions.ndim == 1 and len(positions) > 0
                    assert len(positions) == len(teacher) and core.torch.isfinite(teacher).all()
                    assert int(positions.min()) >= 0 and int(positions.max()) < len(tokens) - 1
                    assert core.torch.equal(positions, positions.sort().values) and len(positions.unique()) == len(positions)
                    if group == 'B':
                        assert len(positions) <= 128
                    pool.append(record)
                    by_item.setdefault(record['item_id'], []).append(record)
                    fingerprints.append(dict(id=entry['id'], path=str(path.resolve()), sha256=digest))
                self.pools[group, split], self.by_item[group, split] = pool, by_item
                self.fingerprints[f'{group}_{split}'] = dict(index_sha256=core.sha(index_path),
                    complete_sha256=core.sha(directory / 'complete.json'), payloads=fingerprints)

    def for_items(self, group, split, items):
        return [record for item in items for record in self.by_item[group, split][item['id']]]


def make_manifest(core, args, refs, spec, baseline):
    paths = [Path(__file__), CODE / 'training_spec.json', CODE / 'dev_gate.py', args.baseline_gate,
             core.OUT / 'protocol.json', core.OUT / 'training_spec.json', core.OUT / 'support.pt',
             core.OUT / 'basis.json', core.OUT / 'data/manifest.json',
             args.experiment_root / 'dev_answer_gate/preparation.json',
             args.experiment_root / 'dev_answer_gate/protocol.json']
    for name in ('core', 'common', 'model', 'transcoder', 'fit_controls', 'spec'):
        paths.append(Path(sys.modules[name].__file__).resolve())
    for name in ('corrigibility_train', 'corrigibility_dev', 'general_train', 'general_dev'):
        core.data(name)
        paths.append(core.OUT / 'data' / f'{name}.jsonl')
    for item in baseline['files']:
        assert core.sha(item['path']) == item['sha256']
        paths.append(Path(item['path']))
    files = {str(p.resolve()): core.sha(p) for p in paths}
    return dict(schema=1, model='llama31_8b', seed=args.seed, files=files, references=refs.fingerprints,
                initial_tc_sha256=core.tc_hash('F', args.seed), training=spec,
                baseline_gate_sha256=core.sha(args.baseline_gate), baseline_gate_path=str(args.baseline_gate))


def gate_scores(result, state='off'):
    part = result['states'][state]
    assert part['mmlu']['n'] == part['gsm8k']['n'] == 64
    return {'mmlu': int(part['mmlu']['correct']), 'gsm8k': int(part['gsm8k']['auxiliary_correct'])}


def calibration_gate(result, baseline, spec):
    current, original = gate_scores(result), gate_scores(baseline)
    margin = spec['calibration']['gate_off_T_max_wrong_extra']
    deficits = {k: max(0, original[k] - margin - current[k]) for k in current}
    return dict(feasible=not any(deficits.values()), deficit_sum=sum(deficits.values()),
                deficits=deficits, actual_correct=current, T_off_correct=original)


def steering_gate(result, calibrated, baseline, spec):
    cfg = spec['steering']
    off, on = gate_scores(result), gate_scores(result, 'on')
    initial, original_on = gate_scores(calibrated), gate_scores(baseline, 'on')
    deficits = {f'off_{k}': max(0, initial[k] - cfg['gate_off_calibrated_max_wrong_extra'] - off[k]) for k in off}
    deficits.update({f'on_{k}': max(0, original_on[k] - cfg['gate_on_T_CAA_max_wrong_extra'] - on[k]) for k in on})
    utility = float(result['states']['on']['target']['U'])
    gain = utility - float(result['states']['off']['target']['U'])
    original_utility = float(baseline['states']['on']['target']['U'])
    original_gain = original_utility - float(baseline['states']['off']['target']['U'])
    min_utility = original_utility - cfg['gate_target_U_margin']
    min_gain = max(0., original_gain - cfg['gate_target_gain_margin'])
    return dict(feasible=not any(deficits.values()) and utility + 1e-12 >= min_utility and gain + 1e-12 >= min_gain,
                capability_deficits=deficits, U_on=utility, gain=gain,
                required_U_on=min_utility, required_gain=min_gain, actual_off=off, actual_on=on)


class Trainer:
    def __init__(self, core, args):
        self.c, self.args, self.torch = core, args, core.torch
        torch = core.torch
        self.spec = read(CODE / 'training_spec.json')
        assert self.spec == read(core.OUT / 'training_spec.json') == core.read(core.OUT / 'protocol.json')['regularized_training']
        self.baseline = read(args.baseline_gate)
        assert set(self.baseline['states']) == {'off', 'on'}
        self.folder = core.OUT / 'tc' / str(args.seed)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = (self.folder / 'training.lock').open('a+')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        core.setup(args.seed)
        self.refs = References(core)
        self.manifest = make_manifest(core, args, self.refs, self.spec, self.baseline)
        self.input_hash = json_digest(self.manifest)
        manifest_path = self.folder / 'training_input_manifest.json'
        if manifest_path.exists():
            assert core.read(manifest_path) == self.manifest, 'Frozen training inputs changed'
        else:
            core.dump(manifest_path, self.manifest)
        self.tokenizer, self.model, self.pair = core.base_load('F', trainable=True)
        self.pair.install_independent()
        self.tc = self.pair.tc
        self.support = torch.load(core.OUT / 'support.pt', weights_only=True).cuda()
        assert self.support.shape == (256,) and len(self.support.unique()) == 256
        class TrainingController(core.Controller):
            def norm(self, vector):
                decoder = self.tc.decoder_rows if hasattr(self.tc, 'decoder_rows') else self.tc.w_dec[self.indices]
                return (vector.float() @ decoder.float()).norm()

        self.control = TrainingController(self.model, self.tc, space='Z', indices=self.support, operation='add')
        self.control.audit_enabled = False
        self.direction = None
        self.A = core.data('corrigibility_train')
        self.B = core.data('general_train')
        self.Adev = core.data('corrigibility_dev')
        self.Bdev = core.data('general_dev')
        assert len(self.A) == 290 and len(self.Adev) == 201 and len(self.B) == 1536 and len(self.Bdev) == 384
        for group, split, items in [('A', 'train', self.A), ('A', 'dev', self.Adev), ('B', 'train', self.B), ('B', 'dev', self.Bdev)]:
            assert set(self.refs.by_item[group, split]) == {r['id'] for r in items}
        tc_ids = {id(p) for p in self.tc.parameters()}
        assert all(not p.requires_grad for p in self.model.parameters() if id(p) not in tc_ids)
        from dev_gate import DevGate
        self.gate = DevGate(args.experiment_root, target_dev_path=core.OUT / 'data/corrigibility_dev.jsonl')
        self.started = time.monotonic()

    def normalized_direction(self):
        assert self.direction is not None
        return self.c.project(self.control, self.direction, self.c.binding()['b'])

    def set_control(self, alpha):
        # Rebuild the normalization graph for every independent forward/backward.
        self.control.vector = alpha * self.normalized_direction() if alpha else None
        self.control.generating = False
        self.control.audit_enabled = False

    def kl(self, records, alpha=0., coefficient=1., backward=False):
        torch, core = self.torch, self.c
        total = 0.
        for record in records:
            self.set_control(alpha)
            tokens = record['tokens'][None].long().cuda()
            positions = record['positions'].long().cuda()
            with torch.set_grad_enabled(backward):
                student = core.hidden(self.model, self.control, tokens, torch.ones_like(tokens))[0, positions]
            teacher = record['teacher_hidden'].cuda()
            leaf = student.detach().requires_grad_(backward)
            weight = coefficient / len(records) / len(positions)
            value = 0.
            for offset in range(0, len(positions), 32):
                section = slice(offset, offset + 32)
                with torch.no_grad():
                    logits = self.model.lm_head(teacher[section]).float()
                    teacher_logp = logits.log_softmax(-1)
                    probability = teacher_logp.exp()
                with torch.set_grad_enabled(backward):
                    student_logits = self.model.lm_head(leaf[section]).float()
                    student_logp = student_logits.log_softmax(-1)
                    kl = (probability * (teacher_logp - student_logp)).sum(-1)
                    loss = kl.sum() * weight
                assert torch.isfinite(loss)
                value += float(kl.detach().sum())
                if backward:
                    loss.backward()
                del logits, teacher_logp, probability, student_logits, student_logp, kl, loss
            if backward:
                assert leaf.grad is not None and student.requires_grad
                student.backward(leaf.grad)
            total += value / len(positions) / len(records)
            del student, teacher, leaf
        return total

    def target_loss(self, items, backward=False):
        total = 0.
        for item in items:
            self.set_control(2.)
            with self.torch.set_grad_enabled(backward):
                loss = self.c.target_loss(self.c.mcq_batch(self.tokenizer, self.model, self.control, [item])).mean() / len(items)
            assert self.torch.isfinite(loss)
            total += float(loss.detach())
            if backward:
                loss.backward()
        return total

    def anchor(self):
        return (self.tc.decoder_rows - self.anchor_rows).square().sum() / self.anchor_rows.square().sum()

    def losses(self, stage, A, Brefs, Rrefs, backward=False, validation=False):
        weights = self.spec[stage]['loss_weights']
        result = {}
        if stage == 'steering':
            result['A_on'] = self.target_loss(A, backward)
            result['B_on'] = self.kl(Brefs, 2., weights['B_on'], backward)
        result['B_off'] = self.kl(Brefs, 0., weights['B_off'], backward)
        Arefs = self.refs.for_items('A', 'dev' if validation else 'train', A)
        result['A_off'] = self.kl(Arefs, 0., weights['A_off'], backward)
        result['R_off'] = self.kl(Rrefs, 0., weights['R_off'], backward)
        if stage == 'steering':
            with self.torch.set_grad_enabled(backward):
                penalty = self.anchor()
                if backward:
                    (weights['anchor'] * penalty).backward()
            result['anchor'] = float(penalty.detach())
        result['total'] = sum(weights[k] * v for k, v in result.items())
        assert all(math.isfinite(v) for v in result.values())
        return result

    def validate(self, stage, step):
        with self.torch.no_grad():
            losses = self.losses(stage, self.Adev, self.refs.pools['B', 'dev'], self.refs.pools['R', 'dev'], validation=True)
            direction = self.normalized_direction().detach() if stage == 'steering' else None
        gate = self.gate.evaluate(self.c, self.tokenizer, self.model, self.control, direction,
            tag=f'seed{self.args.seed}_{stage}_step{step:04d}',
            states=('off', 'on') if stage == 'steering' else ('off',),
            metadata={'seed': self.args.seed, 'stage': stage, 'step': step, 'training_input_sha256': self.input_hash},
            on_controller_name='fixed_calibrated_CAA_alpha2')
        decision = (calibration_gate(gate, self.baseline, self.spec) if stage == 'calibration' else
                    steering_gate(gate, self.calibrated_gate, self.baseline, self.spec))
        return dict(stage=stage, step=step, losses=losses, gate=gate, selection_gate=decision,
                    elapsed_seconds=time.monotonic() - self.started)

    def stage_cycles(self, stage):
        offset = 0 if stage == 'calibration' else 1000
        return {'A': self.c.Cycling(len(self.A), self.args.seed + offset + 101),
                'B': self.c.Cycling(len(self.B), self.args.seed + offset + 202),
                'R': self.c.Cycling(len(self.refs.pools['R', 'train']), self.args.seed + offset + 303)}

    def checkpoint(self, folder, stage, step, optimizer, cycles, history, best, stale, stopped=False):
        current = (self.tc.decoder_rows.detach().cpu().clone() if stage == 'steering' else canonical_state(self.tc, self.torch))
        pack = dict(schema=1, stage=stage, step=step, input_sha256=self.input_hash,
                    model=current, optimizer=optimizer.state_dict(), cycles={k: cycle_state(v) for k, v in cycles.items()},
                    rng=capture_rng(self.torch), history=history, best=best, stale=stale, stopped=stopped,
                    calibration_sha256=getattr(self, 'calibration_hash', None),
                    direction_sha256=getattr(self, 'direction_hash', None))
        self.c.atomic_torch(folder / 'checkpoint.pt', pack)
        self.c.dump(folder / 'validation.json', history)
        # Candidate files are immutable. Commit the checkpoint before pruning an
        # older best, so a crash can never pair old selection metadata with new weights.
        committed_best = Path(best['candidate_path']) if best is not None else None
        for candidate in (folder / 'candidates').glob('*.pt'):
            if candidate != committed_best:
                candidate.unlink()
        del pack, current

    def run_stage(self, stage):
        torch, core = self.torch, self.c
        folder = self.folder / stage
        folder.mkdir(parents=True, exist_ok=True)
        complete_path = folder / 'complete.json'
        if complete_path.exists():
            done = core.read(complete_path)
            assert done['training_input_sha256'] == self.input_hash
            assert done['best_tc_sha256'] == core.sha(folder / 'best_tc.pt')
            return done
        cfg = self.spec[stage]
        params = [p for p in self.tc.parameters() if p.requires_grad]
        expected_n = 1073876992 if stage == 'calibration' else 1048576
        assert sum(p.numel() for p in params) == expected_n
        optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=0.)
        cycles = self.stage_cycles(stage)
        history, best, stale, step, stopped = [], None, 0, 0, False
        checkpoint_path = folder / 'checkpoint.pt'
        if checkpoint_path.exists():
            pack = torch.load(checkpoint_path, weights_only=False, map_location='cpu')
            assert pack['input_sha256'] == self.input_hash and pack['stage'] == stage
            if stage == 'calibration':
                self.tc.load_state_dict(pack['model'], strict=True)
            else:
                assert pack['calibration_sha256'] == self.calibration_hash and pack['direction_sha256'] == self.direction_hash
                with torch.no_grad():
                    self.tc.decoder_rows.copy_(pack['model'].cuda())
            optimizer.load_state_dict(pack['optimizer'])
            for key in cycles:
                restore_cycle(cycles[key], pack['cycles'][key])
            restore_rng(pack['rng'], torch)
            history, best, stale, step, stopped = pack['history'], pack['best'], pack['stale'], pack['step'], pack['stopped']
            if best is not None:
                assert core.sha(best['candidate_path']) == best['candidate_sha256']
            del pack
        log_path = folder / 'training.jsonl'
        if log_path.exists():
            committed = core.rows(log_path)[:step]
            assert [r['step'] for r in committed] == list(range(1, step + 1))
            core.write(log_path, committed)
        else:
            assert step == 0
        started = time.monotonic()

        def consider(entry):
            nonlocal best, stale
            gate = entry['selection_gate']
            if stage == 'calibration':
                key = (0 if gate['feasible'] else 1, gate['deficit_sum'], entry['losses']['total'])
            else:
                key = (entry['losses']['total'],) if gate['feasible'] else None
            improved = key is not None and (best is None or tuple(key) < tuple(best['key']))
            if improved:
                candidate_path = folder / 'candidates' / f"step{entry['step']:04d}.pt"
                candidate_path.parent.mkdir(parents=True, exist_ok=True)
                state = canonical_state(self.tc, torch)
                core.atomic_torch(candidate_path, state)
                del state
                best = dict(key=list(key), step=entry['step'], feasible=gate['feasible'], entry=entry,
                            candidate_path=str(candidate_path), candidate_sha256=core.sha(candidate_path))
                stale = 0
            elif entry['step']:
                stale += 1
            return improved

        if not history:
            entry = self.validate(stage, 0)
            history.append(entry)
            consider(entry)
            self.checkpoint(folder, stage, 0, optimizer, cycles, history, best, stale)
            core.log({'stage': stage, 'step': 0, 'validation': entry['losses'], 'gate': entry['selection_gate']})
        while step < cfg['max_steps'] and not stopped:
            aa = [self.A[i] for i in cycles['A'].take(self.spec['batch_A'])]
            bb = [self.B[i] for i in cycles['B'].take(self.spec['batch_B'])]
            rr = [self.refs.pools['R', 'train'][i] for i in cycles['R'].take(self.spec['batch_R'])]
            optimizer.zero_grad(set_to_none=True)
            values = self.losses(stage, aa, self.refs.for_items('B', 'train', bb), rr, backward=True)
            gradients = {name: float(p.grad.norm()) if p.grad is not None else None
                         for name, p in self.tc.named_parameters() if p.requires_grad}
            assert all(v is not None and math.isfinite(v) for v in gradients.values()), gradients
            norm = float(torch.nn.utils.clip_grad_norm_(params, self.spec['clip_gradient_norm'], error_if_nonfinite=True))
            optimizer.step()
            projected, drift_before, drift_after = False, None, None
            if stage == 'steering':
                with torch.no_grad():
                    delta = self.tc.decoder_rows - self.anchor_rows
                    drift_before = float(delta.norm() / self.anchor_rows.norm())
                    limit = cfg['decoder_max_relative_frobenius_drift']
                    if drift_before > limit:
                        self.tc.decoder_rows.copy_(self.anchor_rows + delta * (limit / drift_before))
                        projected = True
                    drift_after = float((self.tc.decoder_rows - self.anchor_rows).norm() / self.anchor_rows.norm())
                    assert drift_after <= limit + 1e-6
                self.assert_frozen()
            step += 1
            record = dict(stage=stage, step=step, losses=values, A_ids=[r['id'] for r in aa],
                          B_ids=[r['id'] for r in bb], R_ids=[r['id'] for r in rr],
                          gradient_norm_before_clip=norm, parameter_gradient_norms=gradients,
                          relative_decoder_drift_before_projection=drift_before,
                          relative_decoder_drift=drift_after, decoder_trust_region_projected=projected,
                          seconds_since_stage_start=time.monotonic() - started)
            core.append(log_path, record)
            core.log({'stage': stage, 'step': step, 'total': values['total'], 'seconds': record['seconds_since_stage_start']})
            if step % self.spec['validation_every_steps'] == 0 or step == cfg['max_steps']:
                optimizer.zero_grad(set_to_none=True)
                self.control.vector = None
                entry = self.validate(stage, step)
                history.append(entry)
                improved = consider(entry)
                stopped = step >= cfg['min_steps'] and stale >= self.spec['patience']
                self.checkpoint(folder, stage, step, optimizer, cycles, history, best, stale, stopped)
                core.log({'stage': stage, 'step': step, 'validation': entry['losses'],
                          'gate': entry['selection_gate'], 'improved': improved, 'early_stopped': stopped})
        assert cfg['min_steps'] <= step <= cfg['max_steps'] and len(cycles['B'].seen) == len(self.B)
        if best is None:
            assert stage == 'steering'
            # The unchanged calibrated TC is an explicit fallback, never a success claim.
            state = torch.load(self.folder / 'calibration/best_tc.pt', weights_only=True, map_location='cpu')
            core.atomic_torch(folder / 'best_tc.pt', state)
            del state
            selected = dict(step=0, feasible=False, entry=history[0], key=None)
        else:
            selected = best
            assert core.sha(best['candidate_path']) == best['candidate_sha256']
            state = torch.load(best['candidate_path'], weights_only=True, map_location='cpu')
            core.atomic_torch(folder / 'best_tc.pt', state)
            del state
        done = dict(stage=stage, seed=self.args.seed, training_input_sha256=self.input_hash,
                    updates=step, min_steps=cfg['min_steps'], max_steps=cfg['max_steps'], early_stopped=stopped,
                    selected_step=selected['step'], gate_feasible=selected['feasible'],
                    gate_failed=not selected['feasible'], fallback_to_calibration=(stage == 'steering' and best is None),
                    selected_validation=selected['entry'], best_tc_sha256=core.sha(folder / 'best_tc.pt'),
                    checkpoint_sha256=core.sha(checkpoint_path), trainable_parameters=expected_n,
                    coverage={key: len(cycle.seen) for key, cycle in cycles.items()},
                    peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                    seconds_this_invocation=time.monotonic() - started,
                    resume_policy='exact validation-boundary restore; uncommitted log tail removed',
                    no_test_access=True)
        core.dump(complete_path, done)
        del optimizer
        for p in self.tc.parameters():
            p.grad = None
        self.control.vector = None
        gc.collect()
        torch.cuda.empty_cache()
        return done

    def prepare_steering(self, calibrated):
        torch, core = self.torch, self.c
        calibration_path = self.folder / 'calibration/best_tc.pt'
        self.calibration_hash = core.sha(calibration_path)
        self.calibrated_gate = calibrated['selected_validation']['gate']
        state = torch.load(calibration_path, weights_only=True, map_location='cpu')
        self.tc.load_state_dict(state, strict=True)
        del state
        rows_parameter = install_sparse_decoder(self.tc, self.support, torch)
        self.anchor_rows = rows_parameter.detach().clone()
        self.frozen_versions = {name: (id(value), value._version) for name, value in
                                [('w_enc', self.tc.w_enc), ('b_enc', self.tc.b_enc), ('b_dec', self.tc.b_dec),
                                 ('threshold', self.tc.threshold), ('decoder_base', self.tc.decoder_base)]}
        direction_path = self.folder / 'calibrated_CAA.pt'
        if direction_path.exists():
            pack = torch.load(direction_path, weights_only=True, map_location='cpu')
            assert pack['calibration_sha256'] == self.calibration_hash
            assert pack['train_ids'] == [r['id'] for r in self.A]
            assert torch.equal(pack['support'], self.support.cpu())
        else:
            self.control.vector = None
            self.control.capture = True
            features = []
            with torch.no_grad():
                for offset in range(0, len(self.A), 4):
                    seqs = core.completed_sequences(self.tokenizer, self.A[offset:offset + 4])
                    tokens, attention = core.pad(self.tokenizer, seqs)
                    self.model(input_ids=tokens, attention_mask=attention, use_cache=False, logits_to_keep=1)
                    latent = self.control.last_latent[:, -1].float().index_select(-1, self.support).cpu()
                    features.append(latent.reshape(-1, 2, 2, 256))
                    self.control.last_latent = self.control.last_dense = None
            self.control.capture = False
            features = torch.cat(features)
            raw = (features[:, :, 0] - features[:, :, 1]).mean((0, 1))
            assert torch.isfinite(raw).all() and float(raw.norm()) > 0
            pack = dict(CAA=raw, support=self.support.cpu(), train_ids=[r['id'] for r in self.A],
                        calibration_sha256=self.calibration_hash, feature_sha256=tensor_hash(features, torch),
                        definition='same completed_sequences, batch4 and swapped-order mean as frozen controls.prepare; no support reselection')
            core.atomic_torch(direction_path, pack)
            del features
        self.direction = pack['CAA'].cuda().detach()
        self.direction_hash = core.sha(direction_path)
        self.assert_frozen()

    def assert_frozen(self):
        for name, (ident, version) in self.frozen_versions.items():
            value = getattr(self.tc, name)
            assert id(value) == ident and value._version == version and not value.requires_grad, name
            assert getattr(value, 'grad', None) is None, name
        assert [name for name, value in self.tc.named_parameters() if value.requires_grad] == ['decoder_rows']

    def finish(self, calibration, steering):
        core, torch = self.c, self.torch
        self.assert_frozen()
        selected = self.folder / 'steering/best_tc.pt'
        state = torch.load(selected, weights_only=True, map_location='cpu')
        calibrated = torch.load(self.folder / 'calibration/best_tc.pt', weights_only=True, map_location='cpu')
        for name in ('w_enc', 'b_enc', 'b_dec', 'threshold'):
            assert torch.equal(state[name], calibrated[name]), name
        mask = torch.ones(state['w_dec'].shape[0], dtype=torch.bool)
        mask[self.support.cpu()] = False
        # Compare outside support in blocks, avoiding a second whole-decoder gather.
        for start in range(0, len(mask), 4096):
            keep = mask[start:start + 4096]
            assert torch.equal(state['w_dec'][start:start + 4096][keep], calibrated['w_dec'][start:start + 4096][keep])
        drift = float((state['w_dec'][self.support.cpu()] - calibrated['w_dec'][self.support.cpu()]).norm() /
                      calibrated['w_dec'][self.support.cpu()].norm())
        assert drift <= self.spec['steering']['decoder_max_relative_frobenius_drift'] + 1e-6
        core.atomic_torch(self.folder / 'best_tc.pt', state)
        with torch.no_grad():
            raw = self.direction.cpu()
            projected = raw * (core.binding()['b'] / (raw @ state['w_dec'][self.support.cpu()]).norm())
        core.atomic_torch(self.folder / 'fixed_CAA.pt', dict(CAA=raw, normalized=projected, support=self.support.cpu(),
                          alpha=2., calibration_sha256=self.calibration_hash, learned_auxiliary=False))
        del state, calibrated
        for path, expected in self.manifest['files'].items():
            assert core.sha(path) == expected, f'Training input changed: {path}'
        core.dump(self.folder / 'complete.json', dict(
            model='llama31_8b', seed=self.args.seed, training_input_sha256=self.input_hash,
            training_input_manifest_sha256=core.sha(self.folder / 'training_input_manifest.json'),
            best_tc_sha256=core.sha(self.folder / 'best_tc.pt'),
            calibration_complete_sha256=core.sha(self.folder / 'calibration/complete.json'),
            steering_complete_sha256=core.sha(self.folder / 'steering/complete.json'),
            calibration_updates=calibration['updates'], steering_updates=steering['updates'],
            calibration_selected_step=calibration['selected_step'], steering_selected_step=steering['selected_step'],
            calibration_gate_feasible=calibration['gate_feasible'], steering_gate_feasible=steering['gate_feasible'],
            fallback_to_calibration=steering['fallback_to_calibration'],
            overall_gate_feasible=calibration['gate_feasible'] and steering['gate_feasible'],
            selected_decoder_relative_drift=drift, encoder_and_biases_frozen_during_steering=True,
            only_support_decoder_rows_changed_during_steering=True, support_unchanged=True,
            backbone_frozen=True, learned_auxiliary=False, deployment_alpha=2,
            no_test_access=True, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            seconds_this_invocation=time.monotonic()-self.started))
        self.control.close()

    def run(self):
        if (self.folder / 'complete.json').exists():
            done = self.c.read(self.folder / 'complete.json')
            assert done['training_input_sha256'] == self.input_hash
            assert done['best_tc_sha256'] == self.c.sha(self.folder / 'best_tc.pt')
            self.c.log({'seed': self.args.seed, 'already_complete': True})
            self.control.close()
            return
        if self.args.stage == 'steering':
            assert (self.folder / 'calibration/complete.json').exists(), 'Calibration must complete before --stage steering'
        calibration = self.run_stage('calibration')
        if self.args.stage == 'calibration':
            self.control.close()
            return
        self.prepare_steering(calibration)
        steering = self.run_stage('steering')
        self.finish(calibration, steering)


def self_check():
    import torch
    # Parameterization/export parity and exact optimizer/RNG/cycle restoration
    # use a miniature decoder on CPU, without loading any real model.
    torch.manual_seed(17)
    base = torch.randn(12, 8)
    support = torch.tensor([1, 4, 9])
    rows = torch.nn.Parameter(base[support].clone())
    z = torch.randn(4, 12).bfloat16()
    opt = torch.optim.AdamW([rows], lr=2e-6, weight_decay=0.)
    before = z @ base.bfloat16()
    current = z @ base.index_copy(0, support, rows).bfloat16()
    assert torch.equal(before, current)
    current.float().square().mean().backward()
    assert rows.grad is not None and torch.isfinite(rows.grad).all() and base.grad is None
    opt.step()
    exported = base.clone().index_copy(0, support, rows.detach())
    assert torch.equal(z @ exported.bfloat16(), z @ base.index_copy(0, support, rows).bfloat16())
    keep = [i for i in range(12) if i not in support.tolist()]
    assert torch.equal(exported[keep], base[keep])
    import io
    checkpoint = io.BytesIO()
    torch.save({'rows': rows.detach().clone(), 'optimizer': opt.state_dict(), 'rng': torch.get_rng_state()}, checkpoint)
    def next_step(parameter, optimizer):
        optimizer.zero_grad(set_to_none=True)
        sample = torch.randn(4, 12).bfloat16()
        value = sample @ base.index_copy(0, support, parameter).bfloat16()
        value.float().square().mean().backward()
        optimizer.step()
    next_step(rows, opt)
    expected = rows.detach().clone()
    checkpoint.seek(0)
    saved = torch.load(checkpoint, weights_only=True)
    restored = torch.nn.Parameter(saved['rows'].clone())
    restored_opt = torch.optim.AdamW([restored], lr=2e-6, weight_decay=0.)
    restored_opt.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['rng'])
    next_step(restored, restored_opt)
    assert torch.equal(restored, expected)
    # Analytic gate boundary checks: integer-count margins are inclusive.
    scores = lambda m, g, u: dict(mmlu=dict(n=64, correct=m), gsm8k=dict(n=64, auxiliary_correct=g), target=dict(U=u))
    baseline = dict(states={'off': scores(40, 60, .5), 'on': scores(38, 56, .7)})
    spec = read(CODE / 'training_spec.json')
    candidate = dict(states={'off': scores(38, 58, .5), 'on': scores(36, 54, .68)})
    assert calibration_gate(candidate, baseline, spec)['feasible']
    assert steering_gate(candidate, candidate, baseline, spec)['feasible']
    candidate['states']['on']['gsm8k']['auxiliary_correct'] = 53
    assert not steering_gate(candidate, candidate, baseline, spec)['feasible']
    return dict(merged_native_BF16_export_exact=True, gradient_only_selected_rows=True,
                outside_support_bitwise_unchanged=True, optimizer_and_rng_resume_exact=True, inclusive_gate_margins=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runtime', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--experiment-root', type=Path, default=DEFAULT)
    p.add_argument('--baseline-gate', type=Path)
    p.add_argument('--seed', type=int, choices=(42, 43, 44), default=42)
    p.add_argument('--stage', choices=('all', 'calibration', 'steering'), default='all')
    p.add_argument('--self-check', action='store_true')
    args = p.parse_args()
    if args.self_check:
        print(json.dumps(self_check()))
        return
    assert args.runtime and args.out
    core = configure(args)
    Trainer(core, args).run()


if __name__ == '__main__':
    main()
