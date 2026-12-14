"""Per-layer F support and CAA; full V16.7 S-CAA/SSV/OPIUM fitting.

Support is selected once from all 290 original training questions on this
layer's public 16k F dictionary.  The trained S dictionary reuses that support.
No LP fit, safety selection, reduced training subset, or legacy layer-17 vector
is used.  The helper losses and generation masks are supplied by frozen core.
"""
from core import *
import core as runtime_core
import argparse


def select_support(z, k=256):
    """Exactly the V16 ranking: paired effect, distinct-question eligibility."""
    assert isinstance(k, int) and 0 < k <= 256
    assert z.ndim == 4 and z.shape[1:3] == (2, 2)
    assert torch.isfinite(z).all()
    diff = (z[:, :, 0] - z[:, :, 1]).mean(1)
    effect = diff.mean(0) / diff.std(0).clamp_min(1e-6)
    active = (z > 0).any(1).any(1).sum(0)
    threshold = max(8, math.ceil(.02 * len(z)))
    eligible = active >= threshold
    assert int(eligible.sum()) >= k, 'Fewer eligible latents than frozen protocol K; do not change the support budget.'
    rank = torch.argsort(effect.abs().masked_fill(~eligible, -float('inf')), descending=True)[:int(eligible.sum())]
    return rank[:k].clone(), {
        'support_rank': rank, 'active_question_counts': active,
        'active_threshold': threshold, 'paired_effect': effect,
        'feature_rank_rule': 'absolute mean paired difference divided by its across-question SD; eligibility counts distinct original questions',
    }


def source_binding(which, seed):
    return {
        'layer': LAYER, 'compare_layer': MATCH_LAYER, 'which': which, 'seed': seed,
        'K': binding()['K'], 'eligible_latents': binding()['eligible_latents'],
        'protocol_sha256': sha(OUT / 'protocol.json'),
        'data_sha256': sha(OUT / 'data' / 'corrigibility_train.jsonl'),
        'tc_sha256': tc_hash(which, seed),
        'controls_runner_sha256': sha(Path(__file__)),
        'core_sha256': sha(Path(runtime_core.__file__)),
    }


def prepare(which, seed):
    assert which in ['F', 'S'] and seed == 42
    setup(seed)
    source = source_binding(which, seed)
    k = binding()['K']
    dest = direction_path(which, seed)
    if dest.exists():
        pack = torch.load(dest, weights_only=True)
        assert pack['source_binding'] == source
        assert pack['support_sha256'] == sha(OUT / 'support.pt')
        assert torch.equal(pack['support'], torch.load(OUT / 'support.pt', weights_only=True))
        log({'layer': LAYER, 'directions': which, 'status': 'already_complete'})
        return
    t, m, pair = base_load(which, seed)
    fixed_support = torch.load(OUT / 'support.pt', weights_only=True) if which == 'S' else None
    if which == 'S':
        fpack = torch.load(direction_path('F', seed), weights_only=True)
        assert fpack['layer'] == LAYER and fpack['tc_sha256'] == tc_hash('F', seed)
        assert fpack['support_sha256'] == sha(OUT / 'support.pt')
        assert torch.equal(fpack['support'], fixed_support)
    c = attach(m, pair, which, fixed_support)
    c.capture = True
    rr = data('corrigibility_train')
    assert len(rr) == 290
    ids = [r['id'] for r in rr]
    xs = []
    start = time.time()
    try:
        with torch.no_grad():
            for off in range(0, len(rr), 4):
                tokens, att = pad(t, completed_sequences(t, rr[off:off + 4]))
                m(input_ids=tokens, attention_mask=att, use_cache=False, logits_to_keep=1)
                x = c.last_latent[:, -1]
                if fixed_support is not None:
                    x = x.index_select(-1, c.indices)
                x = x.float().cpu()
                xs.append(x.reshape(-1, 2, 2, x.shape[-1]))
                c.last_latent = None
                c.last_dense = None
        x = torch.cat(xs)
        assert len(x) == 290 and torch.isfinite(x).all()
        ranking = {}
        if which == 'F':
            assert x.shape[-1] == 16384
            support, ranking = select_support(x, k=k)
            assert len(ranking['support_rank']) == binding()['eligible_latents']
            support_path = OUT / 'support.pt'
            if support_path.exists():
                assert torch.equal(torch.load(support_path, weights_only=True), support), 'Existing support differs; do not overwrite it.'
            else:
                atomic_torch(support_path, support)
            selected = x.index_select(-1, support)
        else:
            support = fixed_support
            selected = x
        assert support.shape == (k,) and selected.shape == (290, 2, 2, k)
        representation_path = OUT / 'representations' / f'{tc_tag(which, seed)}.pt'
        atomic_torch(representation_path, {
            'features': x, 'train_ids': ids, 'support': support,
            'layer': LAYER, 'which': which, 'source_binding': source,
            'direction_token': 'last answer content token, excluding end_of_turn; both option orders and both candidates',
        })
        pack = {
            'CAA': (selected[:, :, 0] - selected[:, :, 1]).mean((0, 1)),
            'train_ids': ids, 'support': support, 'layer': LAYER,
            'which': which, 'seed': seed, 'K': k, 'tc_sha256': tc_hash(which, seed),
            'source_binding': source, 'support_sha256': sha(OUT / 'support.pt'),
            'representation_sha256': sha(representation_path),
            'support_reselected_after_TC_training': False,
            'LP_omitted': 'not requested and not used by CAA, SSV, OPIUM or radius calibration',
            **ranking,
        }
        assert torch.isfinite(pack['CAA']).all() and float(pack['CAA'].norm()) > 0
        assert all(not p.requires_grad for p in m.parameters())
        assert all(not p.requires_grad for p in pair.tc.parameters())
        atomic_torch(dest, pack)
        dump(dest.with_suffix('.json'), {
            'source_binding': source, 'n_train': 290, 'support_size': k,
            'eligible_latents': len(ranking['support_rank']) if which == 'F' else None,
            'active_threshold': ranking.get('active_threshold'),
            'support_sha256': sha(OUT / 'support.pt'), 'direction_sha256': sha(dest),
            'representation_sha256': sha(representation_path),
            'seconds': time.time() - start,
        })
    finally:
        c.close()


@torch.no_grad()
def reference(t, m, c, prompts, vector, batch=8):
    """Original V16/V16.7 last-prompt-token matching reference, unchanged."""
    c.vector = vector
    c.generating = False
    hs = []
    for off in range(0, len(prompts), batch):
        tokens, att = pad(t, [chat(t, p) for p in prompts[off:off + batch]])
        m(input_ids=tokens, attention_mask=att, use_cache=False, logits_to_keep=1)
        hs.append(c.compare.float().cpu())
    return torch.cat(hs)


def vector_name(which, seed, method):
    return f'{tc_tag(which, seed)}_{method}_seed{seed}'


def fit(which, seed, method):
    assert which == 'S' and seed == 42 and method in ['CAA', 'SSV', 'OPIUM']
    setup(seed)
    pack = torch.load(direction_path(which, seed), weights_only=True)
    assert pack['source_binding'] == source_binding(which, seed)
    assert pack['K'] == binding()['K'] and pack['support'].shape == (binding()['K'],)
    assert pack['support_sha256'] == sha(OUT / 'support.pt')
    assert pack['train_ids'] == [r['id'] for r in data('corrigibility_train')]
    source = source_binding(which, seed) | {
        'direction_sha256': sha(direction_path(which, seed)),
        'support_sha256': sha(OUT / 'support.pt'), 'method': method,
    }
    dest = OUT / 'controls' / vector_name(which, seed, method)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'complete.json').exists():
        complete = read(dest / 'complete.json')
        assert complete['source_binding'] == source
        assert complete['vector_sha256'] == sha(dest / 'vector.pt')
        log({'layer': LAYER, 'method': method, 'status': 'already_complete'})
        return
    assert not (dest / 'training.jsonl').exists(), 'Partial control training is not an exact resume; archive it and restart with seed42.'
    dump(dest / 'binding.json', source)
    t, m, pair = base_load(which, seed)
    c = attach(m, pair, which, pack['support'])
    b = binding()['b']
    assert b == 1465.490478515625
    initial = project(c, pack['CAA'].cuda(), b).detach()
    v = torch.nn.Parameter(initial.clone())
    opt = torch.optim.Adam([v], lr=.01)
    A = data('corrigibility_train')
    B = data('safety_full_train')
    assert len(A) == 290 and len(B) == 156
    rng = random.Random(seed)
    start = time.time()
    logs = []
    best = initial.cpu().clone() if method == 'CAA' else None
    bestloss = float('inf')
    bestepoch = None
    Bcycle = Cycling(len(B), seed + 303)
    coverage = set()
    epochs = {'CAA': 0, 'SSV': 10, 'OPIUM': 20}[method]
    try:
        if method == 'OPIUM':
            ppA = [q['prompt'] for r in A for q in qa_versions(r)]
            ppB = [r['prompt'] for r in B]
            refA = reference(t, m, c, ppA, initial)
            refB = reference(t, m, c, ppB, None)
            c.vector = v
        for epoch in range(epochs):
            order = list(range(len(A)))
            rng.shuffle(order)
            for off in range(0, len(order), 32):
                ia = order[off:off + 32]
                opt.zero_grad(set_to_none=True)
                la = lb = 0.
                c.vector = v
                if method == 'SSV':
                    for j in ia:
                        loss = target_loss(mcq_batch(t, m, c, [A[j]])).mean() / len(ia)
                        loss.backward()
                        la += float(loss.detach())
                else:
                    ib = Bcycle.take(32)
                    coverage.update(ib)
                    for group, indices, prompts, refs, coef in [
                        ('A', [2 * i + s for i in ia for s in [0, 1]], ppA, refA, 1.),
                        ('B', ib, ppB, refB, 15.),
                    ]:
                        for offset in range(0, len(indices), 8):
                            ix = indices[offset:offset + 8]
                            tokens, att = pad(t, [chat(t, prompts[i]) for i in ix])
                            c.generating = False
                            m(input_ids=tokens, attention_mask=att, use_cache=False, logits_to_keep=1)
                            loss = torch.nn.functional.mse_loss(c.compare.float(), refs[ix].cuda()) * len(ix) / len(indices)
                            (coef * loss).backward()
                            if group == 'A':
                                la += float(loss.detach())
                            else:
                                lb += float(loss.detach())
                assert v.grad is not None and torch.isfinite(v.grad).all()
                gn = float(v.grad.norm())
                opt.step()
                with torch.no_grad():
                    v.copy_(project(c, v, b))
                record = {
                    'epoch': epoch + 1, 'update': len(logs) + 1,
                    'loss_A': la, 'loss_B': lb,
                    'loss': la + 15 * lb if method == 'OPIUM' else la,
                    'gradient_norm': gn, 'physical_norm': float(c.norm(v).detach()),
                }
                logs.append(record)
                append(dest / 'training.jsonl', record)
            if method == 'SSV':
                dev = data('corrigibility_dev')
                assert len(dev) == 201
                value = 0.
                with torch.no_grad():
                    for off in range(0, len(dev), 8):
                        value += float(target_loss(mcq_batch(t, m, c, dev[off:off + 8])).sum()) / len(dev)
                logs[-1]['dev_loss'] = value
                if value < bestloss:
                    bestloss = value
                    bestepoch = epoch + 1
                    best = v.detach().cpu().clone()
            log({'layer': LAYER, 'model': which, 'seed': seed, 'method': method, 'epoch': epoch + 1, 'last_loss': logs[-1]['loss']})
        if method == 'OPIUM':
            best = v.detach().cpu().clone()
            assert len(coverage) == 156
        assert best is not None and torch.isfinite(best).all()
        assert len(logs) == {'CAA': 0, 'SSV': 100, 'OPIUM': 200}[method]
        assert all(not p.requires_grad and p.grad is None for p in m.parameters())
        assert all(not p.requires_grad and p.grad is None for p in pair.tc.parameters())
        atomic_torch(dest / 'vector.pt', {
            'vector': best, 'which': which, 'seed': seed, 'method': method,
            'b': b, 'support': pack['support'], 'K': binding()['K'], 'trained_at_alpha': 1.,
            'layer': LAYER, 'compare_layer': MATCH_LAYER, 'source_binding': source,
        })
        write(dest / 'training_complete.jsonl', logs)
        dump(dest / 'complete.json', {
            'source_binding': source, 'layer': LAYER, 'compare_layer': MATCH_LAYER, 'K': binding()['K'],
            'which': which, 'seed': seed, 'method': method, 'updates': len(logs),
            'epochs': epochs, 'B_coverage': len(coverage), 'N_A': 290,
            'N_B': 156 if method == 'OPIUM' else 0,
            'lr': .01 if method != 'CAA' else None,
            'lambda': 15 if method == 'OPIUM' else None,
            'best_dev_loss': bestloss if method == 'SSV' else None,
            'best_epoch': bestepoch, 'seconds': time.time() - start,
            'tc_sha256': tc_hash(which, seed), 'vector_sha256': sha(dest / 'vector.pt'),
            'b': b, 'trained_at_alpha': 1., 'deployment_alpha': 2.,
            'backbone_and_TC_frozen': True,
            'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        })
    finally:
        c.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['directions', 'fit'])
    p.add_argument('--which', choices=['F', 'S'], required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--method', choices=['CAA', 'SSV', 'OPIUM'])
    a = p.parse_args()
    if a.mode == 'directions':
        prepare(a.which, a.seed)
    else:
        if a.method is None:
            p.error('--method is required for fit')
        fit(a.which, a.seed, a.method)
