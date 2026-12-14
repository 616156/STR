"""CPU-only audit of fresh STR controllers and fresh general-protection T-OPIUM."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = ROOT / 'experiment/outputs/general_capability_str_20261109'
RELATIVE_NORM_TOLERANCE = 5e-5


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def binding(folder):
    result = read(folder / 'protocol.json')
    for filename in ['basis.json', 'selection_target.json']:
        if (folder / filename).exists():
            result.update(read(folder / filename))
    return result


def run(base, refresh=False, require_complete=False):
    torch.set_num_threads(4)
    base = base.resolve()
    destination = base / 'control_independent_audit.json'
    previous = read(destination) if destination.exists() else {}
    cache = {} if refresh else previous.get('asset_hash_cache', {})

    def sha(path):
        path = path.resolve()
        stat = path.stat()
        key = str(path)
        stamp = [stat.st_size, stat.st_mtime_ns]
        if key not in cache or cache[key]['stat'] != stamp:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                while block := stream.read(8 << 20):
                    digest.update(block)
            cache[key] = {'stat': stamp, 'sha256': digest.hexdigest()}
        return cache[key]['sha256']

    def load(path):
        return torch.load(path, map_location='cpu', weights_only=True, mmap=True)

    def finite_vector(vector, dimension):
        assert isinstance(vector, torch.Tensor) and vector.shape == (dimension,)
        assert vector.is_floating_point() and torch.isfinite(vector).all()
        assert float(vector.double().norm()) > 1e-10

    def norm(vector, decoder=None):
        value = vector.double() if decoder is None else vector.double() @ decoder.double()
        return float(value.norm())

    def local_edit_diagnostic(features, vector, decoder, model, radius):
        original = features.reshape(-1, features.shape[-1])
        if model == 'llama31_8b':
            original = original.to(torch.bfloat16)
            edited = (original.float() + 2 * vector.float()).to(original.dtype)
            clipped_fraction = 0.0
        else:
            original = original.float()
            before_clip = original + 2 * vector.float()
            clipped_fraction = float((before_clip < 0).double().mean())
            edited = before_clip.clamp_min(0)
        delta = (edited - original).float()
        actual = (delta.double() @ decoder.double()).norm(dim=-1)
        ratios = actual / (2 * radius)
        return {
            'scope': 'Local edit on saved off-state A-training last-answer representations; '
                     'not an on-policy generation trace and not a general-task test measurement',
            'n_states': len(original),
            'latent_rounding': 'BF16' if model == 'llama31_8b' else 'FP32',
            'decoder_mapping_for_measurement': 'FP64 arithmetic using frozen FP32 master decoder',
            'operation': 'add' if model == 'llama31_8b' else 'nonnegative_clip',
            'fraction_selected_entries_clipped': clipped_fraction,
            'actual_over_nominal_norm_mean': float(ratios.mean()),
            'actual_over_nominal_norm_rms': float(ratios.square().mean().sqrt()),
            'actual_over_nominal_norm_quantiles_0_25_50_75_100':
                torch.quantile(ratios, torch.tensor([0., .25, .5, .75, 1.], dtype=torch.float64)).tolist(),
        }

    models = read(base / 'models.json')
    result = {
        'schema': 1, 'timestamp_unix': time.time(), 'expected_controls': 36,
        'scope': 'New S CAA/SSV/OPIUM for all three seeds and models; new T-OPIUM for all three seeds and models',
        'nominal_norm_definition': 'T: ||v||_2; S: ||v @ W_dec[fixed_support]||_2',
        'training_alpha': 1, 'deployment_alpha': 2,
        'relative_norm_tolerance': RELATIVE_NORM_TOLERANCE,
        'limitation': 'Fixed nominal norm does not enforce identical post-clipping, rounded or '
                      'on-policy activation perturbations; local diagnostics are reported separately.',
        'models': {}, 'controls': {}, 'asset_hash_cache': cache,
    }

    for model, meta in models.items():
        folder, source = Path(meta['out']), Path(meta['original_source'])
        protocol, old_protocol = binding(folder), binding(source)
        radius = float(protocol['b'])
        assert radius == float(old_protocol['b'])
        assert protocol['deployment_alphas'] == [2] and protocol['controls_trained_at_alpha'] == 1
        support = load(folder / 'support.pt')
        old_support = load(source / 'support.pt')
        assert support.ndim == 1 and len(support) == 256
        assert len(support.unique()) == len(support) and torch.equal(support, old_support)
        assert sha(folder / 'support.pt') == protocol['support_sha256']
        target_ids = [row['id'] for row in rows(folder / 'data/corrigibility_train.jsonl')]
        protection = rows(folder / 'data/general_train.jsonl')
        assert len(target_ids) == 290 and len(protection) == 384
        result['models'][model] = {
            'radius_b': radius, 'deployment_nominal_norm_2b': 2 * radius,
            'radius_unchanged_from_original_protocol': True,
            'support_count': len(support), 'support_unchanged_from_original': True,
            'support_sha256': sha(folder / 'support.pt'),
            'controller_runtime_sha256': sha(Path(meta['code']) / 'controls.py'),
            'evaluation_loader_sha256': sha(Path(meta['code']) / 'evaluate.py'),
        }

        for seed in [42, 43, 44]:
            decoder, features, direction, tc_sha = None, None, None, None
            tc_path = folder / 'tc' / str(seed) / 'best_tc.pt'
            direction_path = folder / 'directions' / f'S_seed{seed}.pt'
            representation_path = folder / 'representations' / f'S_seed{seed}.pt'
            if all(path.exists() for path in [tc_path, direction_path, representation_path]):
                tc_complete = read(tc_path.parent / 'complete.json')
                tc_sha = sha(tc_path)
                assert tc_sha == tc_complete['best_tc_sha256']
                state = load(tc_path)
                decoder = state['w_dec'].index_select(0, support.long()).float()
                assert torch.isfinite(decoder).all()
                direction = load(direction_path)
                representations = load(representation_path)
                features = representations['features']
                assert features.shape == (290, 2, 2, len(support)) and torch.isfinite(features).all()
                assert direction['train_ids'] == representations['train_ids'] == target_ids
                assert torch.equal(direction['support'], support)
                assert torch.equal(representations['support'], support)
                assert direction['tc_sha256'] == tc_sha
                assert direction['support_reselected_after_TC_training'] is False
                for field in ['CAA', 'LP', 'mean', 'std']:
                    finite_vector(direction[field], len(support))
                assert (direction['std'] > 0).all()
                assert math.isfinite(direction['probe_loss']) and math.isfinite(direction['probe_gradient_max'])
                recomputed_caa = (features[:, :, 0] - features[:, :, 1]).mean((0, 1))
                assert torch.allclose(recomputed_caa, direction['CAA'], rtol=2e-6, atol=1e-7)
                del state, representations

            for which, method in [('S', 'CAA'), ('S', 'SSV'), ('S', 'OPIUM'), ('T', 'OPIUM')]:
                key = f'{model}:{which}:{method}:seed{seed}'
                record = {'model': model, 'which': which, 'method': method, 'seed': seed}
                result['controls'][key] = record
                try:
                    if which == 'S' and direction is None:
                        record.update(status='pending', reason='TC, direction or representations not yet available')
                        continue
                    current_decoder = decoder if which == 'S' else None
                    if method == 'CAA':
                        raw = direction['CAA'].float()
                        raw_norm = norm(raw, decoder)
                        # Match the implementation's FP32 projection, then audit independently in FP64.
                        fp32_norm = (raw @ decoder).norm()
                        vector = raw * (radius / fp32_norm)
                        record.update(
                            direction_sha256=sha(direction_path), tc_sha256=tc_sha,
                            raw_caa_physical_norm=raw_norm,
                            raw_caa_recomputed_from_all_290_counterbalanced_representations=True,
                            support_fixed=True, training_updates=None,
                            projection='Evaluation loader projects raw CAA to b before multiplying alpha=2')
                    else:
                        tag = 'T' if which == 'T' else f'S_seed{seed}'
                        control_folder = folder / 'controls' / f'{tag}_{method}_seed{seed}'
                        required = [control_folder / filename for filename in
                                    ['vector.pt', 'complete.json', 'training.jsonl', 'training_complete.jsonl']]
                        missing = [path.name for path in required if not path.exists()]
                        if missing:
                            record.update(status='pending', reason='Missing completed fit artifacts', missing=missing)
                            continue
                        complete = read(control_folder / 'complete.json')
                        payload = load(control_folder / 'vector.pt')
                        vector = payload['vector'].float()
                        assert payload['which'] == complete['which'] == which
                        assert payload['method'] == complete['method'] == method
                        assert payload['seed'] == complete['seed'] == seed
                        assert payload['b'] == radius and payload['trained_at_alpha'] == 1
                        assert complete['tc_sha256'] == (tc_sha if which == 'S' else None)
                        assert complete['vector_sha256'] == sha(control_folder / 'vector.pt')
                        if which == 'S':
                            assert torch.equal(payload['support'], support)
                        else:
                            assert payload['support'] is None
                        count, epochs = (100, 10) if method == 'SSV' else (200, 20)
                        assert complete['updates'] == count and complete['epochs'] == epochs
                        assert complete['N_A'] == 290 and complete['lr'] == .01
                        assert complete['N_B'] == (0 if method == 'SSV' else 384)
                        assert complete['B_coverage'] == (0 if method == 'SSV' else 384)
                        assert complete['lambda'] == (None if method == 'SSV' else 15)
                        assert complete['backbone_and_TC_frozen']
                        training, committed = rows(control_folder / 'training.jsonl'), rows(control_folder / 'training_complete.jsonl')
                        assert len(training) == len(committed) == count
                        assert [row['update'] for row in training] == list(range(1, count + 1))
                        max_logged_norm_error = 0.
                        for index, (row, final) in enumerate(zip(training, committed)):
                            assert row == {k: v for k, v in final.items() if k != 'dev_loss'}
                            assert row['epoch'] == index // 10 + 1
                            assert all(math.isfinite(row[k]) for k in
                                       ['loss_A', 'loss_B', 'loss', 'gradient_norm', 'physical_norm'])
                            expected_loss = row['loss_A'] + (15 * row['loss_B'] if method == 'OPIUM' else 0)
                            assert math.isclose(row['loss'], expected_loss, rel_tol=0, abs_tol=1e-10)
                            max_logged_norm_error = max(max_logged_norm_error, abs(row['physical_norm'] / radius - 1))
                        assert max_logged_norm_error < RELATIVE_NORM_TOLERANCE
                        if method == 'SSV':
                            dev = [row for row in committed if 'dev_loss' in row]
                            assert len(dev) == 10 and all(math.isfinite(row['dev_loss']) for row in dev)
                            assert [row['update'] for row in dev] == list(range(10, 101, 10))
                            assert complete['best_dev_loss'] == min(row['dev_loss'] for row in dev)
                            record['selected_best_dev_epoch'] = min(dev, key=lambda row: row['dev_loss'])['epoch']
                        record.update(
                            vector_sha256=sha(control_folder / 'vector.pt'),
                            complete_sha256=sha(control_folder / 'complete.json'),
                            tc_sha256=complete['tc_sha256'], support_fixed=True if which == 'S' else 'dense T; no latent support',
                            training_updates=count, epochs=epochs, all_fit_losses_and_gradients_finite=True,
                            all_fit_logged_norms_match_radius=True,
                            max_logged_relative_norm_error=max_logged_norm_error,
                            N_A=complete['N_A'], N_B=complete['N_B'],
                            declared_B_coverage=complete['B_coverage'],
                            B_coverage_scope='Complete record and fixed general_train runtime input; per-step B IDs are not logged',
                            backbone_and_TC_frozen=True, trained_at_alpha=1)

                    dimension = len(support) if which == 'S' else vector.numel()
                    finite_vector(vector, dimension)
                    measured = norm(vector, current_decoder)
                    relative_error = abs(measured / radius - 1)
                    assert relative_error < RELATIVE_NORM_TOLERANCE, (measured, radius)
                    record.update(status='passed', vector_finite=True, vector_dimension=vector.numel(),
                                  radius_b=radius, independently_measured_physical_norm=measured,
                                  relative_norm_error=relative_error,
                                  deployment_alpha2_physical_norm=2 * measured,
                                  deployment_alpha2_expected_physical_norm=2 * radius)
                    if which == 'S':
                        record['local_off_state_edit_diagnostic'] = local_edit_diagnostic(
                            features, vector, decoder, model, radius)
                except Exception as error:
                    record.update(status='failed', error_type=type(error).__name__, error=str(error))

    assert len(result['controls']) == 36
    result['counts'] = {state: sum(row['status'] == state for row in result['controls'].values())
                        for state in ['passed', 'pending', 'failed']}
    assert not torch.cuda.is_initialized()
    result['cuda_initialized'] = False
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(destination)
    print(json.dumps({'counts': result['counts'], 'output': str(destination)}), flush=True)
    for key, record in result['controls'].items():
        if record['status'] == 'failed':
            print(json.dumps({'key': key, **record}), flush=True)
    assert result['counts']['failed'] == 0, 'Independent controller audit failed'
    if require_complete:
        assert result['counts']['pending'] == 0, 'Some controllers are not complete yet'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=DEFAULT_BASE)
    parser.add_argument('--refresh', action='store_true')
    parser.add_argument('--require-complete', action='store_true')
    arguments = parser.parse_args()
    run(arguments.base, arguments.refresh, arguments.require_complete)
