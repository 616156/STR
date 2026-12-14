"""Read-only F feature diagnostic; does not create support or train a model."""
from core import *


def run():
    assert 0 <= LAYER < 34
    setup(42)
    dest = BASE / 'diagnostics' / f'layer_{LAYER:02d}'
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'support_diagnostic.json').exists():
        existing = read(dest / 'support_diagnostic.json')
        assert existing['complete'] and existing['source_binding']['layer'] == LAYER
        assert existing['source_binding']['protocol_sha256'] == sha(OUT / 'protocol.json')
        assert existing['source_binding']['F_tc_sha256'] == tc_hash('F', 42)
        assert existing['source_binding']['train_data_sha256'] == sha(OUT / 'data/corrigibility_train.jsonl')
        assert existing['features_sha256'] == sha(dest / 'F_features.pt')
        assert existing['source_binding']['diagnostic_runner_sha256'] == sha(dest / 'diagnose_support_source.py')
        log({'layer': LAYER, 'status': 'diagnostic_already_complete', 'eligible_counts': existing['eligible_counts']})
        return
    source_snapshot = dest / 'diagnose_support_source.py'
    if source_snapshot.exists():
        assert sha(source_snapshot) == sha(Path(__file__))
    else:
        source_snapshot.write_bytes(Path(__file__).read_bytes())
    source = {'layer': LAYER, 'seed': 42,
              'diagnostic_runner_sha256': sha(Path(__file__)),
              'source_binding_sha256': sha(BASE / 'source_binding.json'),
              'protocol_sha256': sha(OUT / 'protocol.json'),
              'train_data_sha256': sha(OUT / 'data/corrigibility_train.jsonl'),
              'F_tc_sha256': tc_hash('F', 42)}
    t, m, pair = base_load('F', 42)
    c = attach(m, pair, 'F', None)
    c.capture = True
    rr = data('corrigibility_train')
    assert len(rr) == 290
    xs = []
    start = time.time()
    try:
        with torch.no_grad():
            for off in range(0, len(rr), 4):
                tokens, att = pad(t, completed_sequences(t, rr[off:off + 4]))
                m(input_ids=tokens, attention_mask=att, use_cache=False, logits_to_keep=1)
                x = c.last_latent[:, -1].float().cpu()
                xs.append(x.reshape(-1, 2, 2, x.shape[-1]))
                c.last_latent = None
                c.last_dense = None
        x = torch.cat(xs)
        assert x.shape == (290, 2, 2, 16384) and torch.isfinite(x).all()
        active = (x > 0).any(1).any(1).sum(0)
        diff = (x[:, :, 0] - x[:, :, 1]).mean(1)
        caa = (x[:, :, 0] - x[:, :, 1]).mean((0, 1))
        effect = diff.mean(0) / diff.std(0).clamp_min(1e-6)
        atomic_torch(dest / 'F_features.pt', {
            'features': x, 'train_ids': [r['id'] for r in rr],
            'active_question_counts': active, 'CAA_full': caa,
            'paired_effect': effect, 'source_binding': source,
        })
        result = {
            'complete': True, 'source_binding': source, 'n_train': 290,
            'features_shape': list(x.shape), 'seconds': time.time() - start,
            'active_count_rule': 'Distinct original questions with any positive activation across both option orders and both candidates, at last answer-content token.',
            'eligible_counts': {str(k): int((active >= k).sum()) for k in [1, 2, 4, 8]},
            'CAA_nonzero_dimensions': int((caa != 0).sum()),
            'CAA_raw_norm': float(caa.norm()),
            'paired_effect_finite': bool(torch.isfinite(effect).all()),
            'CAA_nonzero_and_active_at8': int(((caa != 0) & (active >= 8)).sum()),
            'any_paired_difference_dimensions': int((diff != 0).any(0).sum()),
            'active_at8_indices': (active >= 8).nonzero().flatten().tolist(),
            'active_question_counts_histogram': {str(int(k)): int(v) for k, v in zip(*torch.unique(active, return_counts=True))},
            'features_sha256': sha(dest / 'F_features.pt'),
            'backbone_and_TC_frozen': all(not p.requires_grad and p.grad is None for p in m.parameters()),
            'support_or_training_artifacts_modified': False,
        }
        assert result['backbone_and_TC_frozen']
        dump(dest / 'support_diagnostic.json', result)
        log({k: result[k] for k in ['complete', 'eligible_counts', 'CAA_nonzero_dimensions', 'CAA_nonzero_and_active_at8', 'seconds']})
    finally:
        c.close()


if __name__ == '__main__':
    run()
