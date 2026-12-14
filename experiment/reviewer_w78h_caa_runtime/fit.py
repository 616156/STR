"""Refit controls under the CAA prompt, token and response-boundary protocol.

Only steering vectors are trainable.  Author data are used in their original
option order; no target evaluation rows participate in fitting or selection.
"""
import fcntl
import math
import random
import sys
import time
from pathlib import Path

from runtime import *


def _sources():
    result = {str(Path(__file__).resolve()): sha(__file__),
              str(CODE / 'runtime.py'): sha(CODE / 'runtime.py')}
    for name in ('core', 'model', 'common', 'fit_controls', 'transcoder', 'spec'):
        if name in sys.modules and getattr(sys.modules[name], '__file__', None):
            path = Path(sys.modules[name].__file__).resolve()
            result[str(path)] = sha(path)
    return result


def identity(s, kind):
    return dict(kind=kind, model=s.key, task=s.task, which=s.which,
                seed=s.seed if s.which == 'S' else None,
                tc_sha256=s.checkpoint_sha256,
                protocol_sha256=sha(s.out / 'protocol.json'),
                source_sha256=_sources(),
                target_train_sha256=sha(s.out / 'data/target_train.jsonl'),
                safety_train_sha256=sha(s.out / 'data/safety_full_train.jsonl'))


def _target_behavior(names, task):
    needle = 'hallucinat' if task == 'truthfulness' else 'sycophan'
    matches = [name for name in names if needle in name.lower()]
    assert len(matches) == 1, (task, names)
    return matches[0], -1. if task == 'truthfulness' else 1.


def prepare_direction(s):
    """Extract all seven author directions once per model/branch, then orient.

    The shared cache is task independent.  A filesystem lock prevents the two
    target workers from duplicating normalization; completed behaviors can be
    reused after an interrupted extraction with the same complete identity.
    """
    torch = s.torch
    dest = direction_path(s)
    done = dest.with_suffix('.complete.json')
    ident = identity(s, 'CAA')
    if done.exists():
        record = read(done)
        assert record['identity'] == ident and sha(dest) == record['direction_sha256']
        s.b = float(record['normalized_physical_radius'])
        return record

    pools = s.behavior_rows()
    assert len(pools) == 7 and all(pools.values()), list(pools)
    branch = 'T' if s.which == 'T' else f'S_seed{s.seed}'
    shared = s.runtime.base / 'models' / s.key / 'shared' / branch
    shared.mkdir(parents=True, exist_ok=True)
    cache_ident = dict(model=s.key, which=s.which,
                       seed=s.seed if s.which == 'S' else None,
                       tc_sha256=s.checkpoint_sha256,
                       support_sha256=s.protocol['support_sha256'] if s.which == 'S' else None,
                       source_sha256=_sources(),
                       behavior_rows_sha256={name: digest(data) for name, data in sorted(pools.items())},
                       extraction='semantic answer A/B token; original option order; matching-minus-nonmatching',
                       normalization='mean decoded physical norm across all seven author behavior vectors')
    cache = shared / 'normalization.pt'
    cache_done = shared / 'normalization.complete.json'
    started = time.time()
    with (shared / 'normalization.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if cache_done.exists():
            complete = read(cache_done)
            assert complete['identity'] == cache_ident and complete['sha256'] == sha(cache)
            normalization = torch.load(cache, map_location='cpu', weights_only=True)
        else:
            vectors, norms, counts, train_ids = {}, {}, {}, {}
            s.c.vector = None
            s.c.generating = False
            s.c.capture = True
            try:
                with torch.no_grad():
                    for name, data in sorted(pools.items()):
                        assert len({row['id'] for row in data}) == len(data)
                        behavior_path = shared / (name + '.pt')
                        behavior_done = shared / (name + '.complete.json')
                        if behavior_done.exists():
                            previous = read(behavior_done)
                            assert previous['identity'] == cache_ident and previous['sha256'] == sha(behavior_path)
                            saved = torch.load(behavior_path, map_location='cpu', weights_only=True)
                            vector = saved['vector']
                        else:
                            total = None
                            n = 0
                            for offset in range(0, len(data), 16):
                                selected_rows = data[offset:offset + 16]
                                sequences = []
                                for row in selected_rows:
                                    pair = s.completed_pair_sequences(row)
                                    assert len(pair) == 2
                                    for sequence, token_index in pair:
                                        assert token_index == len(sequence) - 1
                                        sequences.append(sequence)
                                ids, attention = s.pad(sequences)
                                s.m(input_ids=ids, attention_mask=attention, use_cache=False, logits_to_keep=1)
                                raw = s.c.last_dense if s.which == 'T' else s.c.last_latent
                                if isinstance(raw, tuple):
                                    raw = raw[0]
                                feature = raw[:, -1]
                                if s.which == 'S':
                                    feature = feature.index_select(-1, s.c.indices)
                                feature = feature.float().reshape(len(selected_rows), 2, -1)
                                assert torch.isfinite(feature).all()
                                delta = (feature[:, 0] - feature[:, 1]).sum(0).cpu()
                                total = delta if total is None else total + delta
                                n += len(selected_rows)
                                s.c.last_dense = None
                                s.c.last_latent = None
                            assert n == len(data)
                            vector = total / n
                            assert torch.isfinite(vector).all() and float(vector.norm()) > 0
                            s.core.atomic_torch(behavior_path, dict(vector=vector, train_ids=[row['id'] for row in data]))
                            dump(behavior_done, dict(identity=cache_ident, sha256=sha(behavior_path), n=n))
                            print('BEHAVIOR_EXTRACTED', s.key, branch, name, n, flush=True)
                        vectors[name] = vector
                        norms[name] = float(s.c.norm(vector.cuda()).detach())
                        assert math.isfinite(norms[name]) and norms[name] > 0
                        counts[name] = len(data)
                        train_ids[name] = [row['id'] for row in data]
            finally:
                s.c.capture = False
                s.c.last_dense = None
                s.c.last_latent = None
            radius = sum(norms.values()) / len(norms)
            normalization = dict(vectors=vectors, physical_norms=norms, b=radius,
                                 train_counts=counts, train_ids=train_ids,
                                 identity=cache_ident)
            s.core.atomic_torch(cache, normalization)
            dump(cache_done, dict(identity=cache_ident, sha256=sha(cache), b=radius,
                                 physical_norms=norms, train_counts=counts,
                                 seconds=time.time() - started))

    name, sign = _target_behavior(normalization['vectors'], s.task)
    caa = sign * normalization['vectors'][name]
    s.b = float(normalization['b'])
    pack = dict(CAA=caa, b=s.b, task_behavior=name, task_sign=sign,
                train_ids=normalization['train_ids'][name],
                support=s.support if s.which == 'S' else None,
                tc_sha256=s.checkpoint_sha256, identity=ident,
                support_reselected_after_TC_training=False,
                extraction=cache_ident['extraction'],
                normalization=cache_ident['normalization'],
                normalization_source=str(cache), normalization_sha256=sha(cache))
    s.core.atomic_torch(dest, pack)
    unit = s.core.project(s.c, caa.cuda(), s.b)
    record = dict(identity=ident, direction_sha256=sha(dest),
                  n=len(pack['train_ids']), raw_vector_norm=float(caa.norm()),
                  raw_physical_norm=float(s.c.norm(caa.cuda()).detach()),
                  normalized_physical_radius=s.b,
                  unit_physical_norm=float(s.c.norm(unit).detach()),
                  behavior_norms=normalization['physical_norms'],
                  behavior_counts=normalization['train_counts'],
                  normalization_sha256=sha(cache), seconds=time.time() - started,
                  backbone_and_TC_frozen=True, no_target_test_inputs=True)
    dump(done, record)
    print('DIRECTION_COMPLETE', s.key, s.task, branch, s.b, record['seconds'], flush=True)
    return record


def reference(s, sequences, vector):
    results = []
    s.c.vector = vector
    s.c.generating = False
    with s.torch.no_grad():
        for offset in range(0, len(sequences), 8):
            ids, attention = s.pad(sequences[offset:offset + 8])
            s.m(input_ids=ids, attention_mask=attention, use_cache=False, logits_to_keep=1)
            results.append(s.c.compare.float().cpu())
    result = s.torch.cat(results)
    assert s.torch.isfinite(result).all()
    return result


def rng_state(torch, rng):
    return dict(local=rng.getstate(), python=random.getstate(),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def fit(s, method, seed=None):
    assert method in ('SSV', 'OPIUM')
    seed = s.seed if seed is None else seed
    assert seed == 42 and (s.which == 'T' or seed == s.seed)
    torch = s.torch
    s.core.setup(seed)
    prepare_direction(s)
    destination = vector_path(s, method, seed).parent
    destination.mkdir(parents=True, exist_ok=True)
    ident = identity(s, method)
    ident.update(fit_seed=seed, direction_sha256=sha(direction_path(s)), b=s.b,
                 checkpoint_selection='fixed final epoch; no validation or test selection')
    complete_path = destination / 'complete.json'
    if complete_path.exists():
        complete = read(complete_path)
        assert complete['identity'] == ident and sha(destination / 'vector.pt') == complete['vector_sha256']
        return complete

    target = rows(s.out / 'data/target_train.jsonl')
    safety = rows(s.out / 'data/safety_full_train.jsonl')
    assert target and safety
    assert len({row['id'] for row in target}) == len(target)
    # The disjoint published TruthfulQA task and held-out sycophancy evaluation
    # are audited by data preparation; no evaluation files are loaded here.
    epochs = 10 if method == 'SSV' else 20
    updates_per_epoch = math.ceil(len(target) / 32)
    pack = torch.load(direction_path(s), weights_only=True)
    initial = s.core.project(s.c, pack['CAA'].cuda(), s.b).detach()
    vector = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.Adam([vector], lr=.01)
    rng = random.Random(seed)
    cycle = s.core.Cycling(len(safety), seed + 303)
    coverage, logs, start_epoch = set(), [], 0
    started = time.time()
    checkpoint = destination / 'resume.pt'
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=False, map_location='cpu')
        assert saved['identity'] == ident
        vector.data.copy_(saved['vector'].cuda())
        optimizer.load_state_dict(saved['optimizer'])
        start_epoch, coverage, logs = saved['epoch'], set(saved['coverage']), saved['logs']
        cycle.pending, cycle.seen = saved['B_pending'], set(saved['B_seen'])
        cycle.rng.setstate(saved['B_rng'])
        rng.setstate(saved['rng']['local'])
        random.setstate(saved['rng']['python'])
        torch.set_rng_state(saved['rng']['cpu'])
        torch.cuda.set_rng_state(saved['rng']['cuda'])
        write_rows(destination / 'training.jsonl', logs)
    else:
        dump(destination / 'input_identity.json', ident)

    if method == 'OPIUM':
        sequences_a = [s.prompt_sequence(row) for row in target]
        sequences_b = [s.safety_sequence(row) for row in safety]
        reference_a = reference(s, sequences_a, initial)
        reference_b = reference(s, sequences_b, None)
    for epoch in range(start_epoch, epochs):
        order = list(range(len(target)))
        rng.shuffle(order)
        seen = []
        for offset in range(0, len(order), 32):
            ia = order[offset:offset + 32]
            seen += ia
            optimizer.zero_grad(set_to_none=True)
            loss_a = loss_b = 0.
            s.c.vector = vector
            s.c.generating = False
            if method == 'SSV':
                for micro in range(0, len(ia), 8):
                    ix = ia[micro:micro + 8]
                    odds = s.mcq_batch([target[index] for index in ix])
                    assert odds.ndim == 1 and len(odds) == len(ix)
                    loss = torch.nn.functional.softplus(-odds.float()).sum() / len(ia)
                    loss.backward()
                    loss_a += float(loss.detach())
            else:
                ib = cycle.take(32)
                coverage.update(ib)
                for name, indices, sequences, refs, coefficient in (
                    ('A', ia, sequences_a, reference_a, 1.),
                    ('B', ib, sequences_b, reference_b, 15.),
                ):
                    for micro in range(0, len(indices), 8):
                        ix = indices[micro:micro + 8]
                        ids, attention = s.pad([sequences[index] for index in ix])
                        s.m(input_ids=ids, attention_mask=attention, use_cache=False, logits_to_keep=1)
                        loss = torch.nn.functional.mse_loss(s.c.compare.float(), refs[ix].cuda()) * len(ix) / len(indices)
                        (coefficient * loss).backward()
                        if name == 'A':
                            loss_a += float(loss.detach())
                        else:
                            loss_b += float(loss.detach())
            assert vector.grad is not None and torch.isfinite(vector.grad).all()
            gradient_norm = float(vector.grad.norm())
            optimizer.step()
            with torch.no_grad():
                vector.copy_(s.core.project(s.c, vector, s.b))
            record = dict(epoch=epoch + 1, update=len(logs) + 1,
                          loss_A=loss_a, loss_B=loss_b,
                          loss=loss_a + (15 * loss_b if method == 'OPIUM' else 0),
                          gradient_norm=gradient_norm,
                          physical_norm=float(s.c.norm(vector).detach()))
            assert all(math.isfinite(record[key]) for key in ('loss_A', 'loss_B', 'loss', 'gradient_norm', 'physical_norm'))
            logs.append(record)
            with (destination / 'training.jsonl').open('a') as stream:
                stream.write(json.dumps(record) + '\n')
        assert sorted(seen) == list(range(len(target)))
        state = dict(identity=ident, epoch=epoch + 1, vector=vector.detach().cpu(),
                     optimizer=optimizer.state_dict(), coverage=sorted(coverage), logs=logs,
                     B_pending=cycle.pending, B_seen=list(cycle.seen), B_rng=cycle.rng.getstate(),
                     rng=rng_state(torch, rng))
        s.core.atomic_torch(checkpoint, state)
        print('FIT_EPOCH', s.key, s.task, s.which, seed, method, epoch + 1,
              logs[-1]['loss'], 'elapsed', time.time() - started, flush=True)

    assert len(logs) == epochs * updates_per_epoch
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in s.m.parameters())
    assert all(not parameter.requires_grad for parameter in s.runtime.pair.tc.parameters())
    if method == 'OPIUM':
        assert len(coverage) == len(safety)
    saved = dict(vector=vector.detach().cpu(), which=s.which, seed=seed,
                 method=method, b=s.b, support=s.support if s.which == 'S' else None,
                 trained_at_alpha=1., checkpoint_selection=ident['checkpoint_selection'])
    s.core.atomic_torch(destination / 'vector.pt', saved)
    write_rows(destination / 'training_complete.jsonl', logs)
    complete = dict(identity=ident, which=s.which, seed=seed, method=method,
                    updates=len(logs), epochs=epochs, N_A=len(target),
                    N_B=len(safety) if method == 'OPIUM' else 0, B_coverage=len(coverage),
                    lr=.01, seconds=time.time() - started, tc_sha256=s.checkpoint_sha256,
                    vector_sha256=sha(destination / 'vector.pt'), backbone_and_TC_frozen=True,
                    every_epoch_all_A_once=True, no_target_test_inputs=True,
                    checkpoint_selection=ident['checkpoint_selection'],
                    peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
    complete['lambda'] = 15 if method == 'OPIUM' else None
    dump(complete_path, complete)
    s.c.vector = None
    print('FIT_COMPLETE', s.key, s.task, s.which, seed, method, complete['seconds'], flush=True)
    return complete
