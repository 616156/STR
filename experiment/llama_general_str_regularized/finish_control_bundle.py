"""Fit required controllers after TC selection; never reads capability tests."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=('T', 'old_STR', 'new_STR'), required=True)
    parser.add_argument('--seed', type=int, choices=(42, 43, 44), required=True)
    args = parser.parse_args()
    cfg = read(BASE / 'comparison_models.json')[args.variant]
    out, code, which = Path(cfg['out']), Path(cfg['code']), cfg['which']
    destination = BASE / 'control_bundles' / f'{args.variant}_seed{args.seed}'
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / 'lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.time()
        environment = dict(os.environ, **cfg['env'])
        def run(*arguments):
            subprocess.run([sys.executable, str(code / 'controls.py'), *arguments],
                           env=environment, cwd=ROOT, check=True)
        direction = out / 'directions' / ('T.pt' if which == 'T' else f'S_seed{args.seed}.pt')
        if args.variant == 'new_STR':
            tc = out / 'tc' / str(args.seed)
            training = read(tc / 'complete.json')
            assert training['best_tc_sha256'] == sha(tc / 'best_tc.pt')
            if not direction.exists():
                run('directions', '--which', 'S', '--seed', str(args.seed))
            import torch
            fresh = torch.load(direction, weights_only=True, map_location='cpu')
            fixed = torch.load(tc / 'fixed_CAA.pt', weights_only=True, map_location='cpu')
            assert torch.equal(fresh['support'], fixed['support'])
            assert torch.equal(fresh['CAA'], fixed['CAA']), 'Fresh CAA differs from the fixed training direction'
            assert fresh['tc_sha256'] == training['best_tc_sha256']
            parity = dict(fresh_CAA_exactly_matches_fixed_training_CAA=True,
                          fresh_direction_sha256=sha(direction), fixed_direction_sha256=sha(tc / 'fixed_CAA.pt'))
        else:
            parity = dict(reused_direction=True, direction_sha256=sha(direction))
        controls = {}
        for method in ('SSV', 'OPIUM'):
            tag = 'T' if which == 'T' else f'S_seed{args.seed}'
            folder = out / 'controls' / f'{tag}_{method}_seed{args.seed}'
            if not (folder / 'complete.json').exists():
                run('fit', '--which', which, '--seed', str(args.seed), '--method', method)
            result = read(folder / 'complete.json')
            assert result['vector_sha256'] == sha(folder / 'vector.pt')
            assert result['updates'] == (100 if method == 'SSV' else 200)
            assert result['backbone_and_TC_frozen']
            if which == 'S':
                assert result['tc_sha256'] == sha(out / 'tc' / str(args.seed) / 'best_tc.pt')
            if method == 'OPIUM':
                assert result['N_B'] == result['B_coverage'] == 1536
            controls[method] = dict(path=str(folder), complete_sha256=sha(folder / 'complete.json'), **result)
        complete = dict(variant=args.variant, seed=args.seed, direction=parity,
                        controls=controls, seconds=time.time()-started, alpha_for_final_evaluation=2,
                        no_test_access=True,
                        protection_train_sha256=sha(out / 'data/general_train.jsonl'))
        temporary = destination / 'complete.json.tmp'
        temporary.write_text(json.dumps(complete, indent=2))
        temporary.replace(destination / 'complete.json')
        print(json.dumps(complete), flush=True)


if __name__ == '__main__':
    main()
