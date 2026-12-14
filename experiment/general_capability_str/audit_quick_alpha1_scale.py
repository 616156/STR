"""CPU-only check of alpha1 payloads against the prior same-weight alpha2 run."""
from pathlib import Path
import argparse
import hashlib
import json

import torch

from analyze_results import dump, read, sha
from analyze_quick_alpha1_small import DEFAULT


def vector_hash(value):
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()


def run(base, allow_partial=False):
    base = base.resolve()
    previous = base.parent.parent / 'protection_answer_eval' / 'control_payloads'
    configs = read(base / 'protocol.json')['fixed_configs']
    records, pending = [], []
    for cfg in configs:
        path = base / 'control_payloads' / cfg['model'] / (cfg['control_id'] + '.json')
        if not path.exists():
            pending.append(str(path))
            continue
        prior = previous / cfg['model'] / (cfg['control_id'].replace('_a1', '_a2') + '.json')
        new, old = read(path), read(prior)
        assert new['config'] == cfg
        assert all(new['config'][k] == old['config'][k] for k in ('model', 'which', 'method', 'seed'))
        assert new['tc_sha256'] == old['tc_sha256']
        assert new['source_payload'] == old['source_payload']
        assert new['vector_dtype'] == old['vector_dtype'] and new['vector_shape'] == old['vector_shape']
        assert new['off'] == old['off'] == (cfg['method'] == 'off')
        rec = dict(model=cfg['model'], which=cfg['which'], method=cfg['method'], seed=42,
                   new_payload=str(path), new_sha256=sha(path), previous_payload=str(prior), previous_sha256=sha(prior),
                   same_source_and_selected_TC=True, off=new['off'])
        if new['off']:
            assert new['alpha'] == old['alpha'] == 0
            assert new['vector_l2_norm'] == old['vector_l2_norm'] == 0
            assert new['vector_bytes_sha256'] is old['vector_bytes_sha256'] is None
            rec['norm_ratio'] = None
        else:
            assert new['alpha'] == 1 and old['alpha'] == 2
            assert sha(new['source_payload']['path']) == new['source_payload']['sha256']
            ratio = new['vector_l2_norm'] / old['vector_l2_norm']
            assert abs(ratio - .5) < 1e-6
            rec.update(norm_ratio=ratio, old_vector_l2_norm=old['vector_l2_norm'], new_vector_l2_norm=new['vector_l2_norm'])
            if cfg['method'] in ('SSV', 'OPIUM'):
                v = torch.load(new['source_payload']['path'], map_location='cpu', weights_only=True)['vector']
                assert torch.isfinite(v).all()
                assert vector_hash(v * 1) == new['vector_bytes_sha256']
                assert vector_hash(v * 2) == old['vector_bytes_sha256']
                rec['both_actual_payload_byte_hashes_reproduced_from_source_vector'] = True
            else:
                rec['both_actual_payload_byte_hashes_reproduced_from_source_vector'] = False
                rec['CAA_scope'] = 'Same frozen source direction, TC and projection runtime; recorded applied-vector norm ratio checked. No GPU projection rerun or claim that post-clipping hidden-state displacement halves.'
        records.append(rec)
    result = dict(complete=not pending, expected_payloads=24, audited_payloads=len(records), records=records,
                  pending=pending, cpu_only=True, script_sha256=sha(__file__),
                  scope='Checks applied steering-vector coordinates and immutable sources. Latent clipping and subsequent network computation are nonlinear; actual hidden-state or output changes need not scale linearly.')
    dump(base / 'analysis/control_scale_audit.json', result)
    print(json.dumps(dict(complete=not pending, audited=len(records), pending=len(pending))))
    assert allow_partial or not pending


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, default=DEFAULT)
    p.add_argument('--allow-partial', action='store_true')
    args = p.parse_args()
    run(args.base, args.allow_partial)
