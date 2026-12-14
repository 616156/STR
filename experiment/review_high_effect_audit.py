"""Independent, CPU-only item bootstrap of one complete high-strength contrast."""
from pathlib import Path
import csv, datetime, hashlib, json
import numpy as np
BASE = Path('/home/hnyu/NeuroSep/experiment/outputs/review_20261106')
CAP = BASE / 'capability_preservation'
raw = CAP / 'per_example/mmlu/llama31_8b'
source_hashes = {}

def load(name):
    p = raw / name / 'predictions.jsonl'
    source_hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    records = sorted((json.loads(line) for line in p.open() if line.strip()), key=lambda r: r['index'])
    assert len(records) == 14042 and [r['index'] for r in records] == list(range(14042))
    assert len({r['id'] for r in records}) == 14042
    return records
reference = load('T_off')
ids = [r['id'] for r in reference]
subjects = np.array([r['subject'] for r in reference])
toff = np.array([r['correct'] for r in reference], dtype=float)

def aligned(name):
    records = load(name)
    assert [r['id'] for r in records] == ids
    assert all((r['subject'] == s for r, s in zip(records, subjects)))
    return np.array([r['correct'] for r in records], dtype=float)
soff = np.mean([aligned(f'S_seed{s}_off') for s in [42, 43, 44]], axis=0)
son = np.mean([aligned(f'S_seed{s}_SSV_seed{s}_a4') for s in [42, 43, 44]], axis=0)
ton = np.mean([aligned(f'T_SSV_seed{s}_a4') for s in [42, 43, 44]], axis=0)
labels = ['B', 'D', 'S_minus_T']
values = np.stack([son - soff - (ton - toff), son - toff, son - ton], axis=-1)
assert np.allclose(values[:, 0] + soff - toff, values[:, 2], rtol=0, atol=1e-15)
rng = np.random.default_rng(20260926)
repetitions = 10000
boot = np.zeros((repetitions, len(labels)))
strata = [np.flatnonzero(subjects == s) for s in sorted(set(subjects))]
assert len(strata) == 57
for indices in strata:
    local = values[indices]
    for start in range(0, repetitions, 500):
        chosen = rng.integers(0, len(indices), size=(min(500, repetitions - start), len(indices)))
        boot[start:start + len(chosen)] += local[chosen].sum(axis=1)
boot *= 100 / len(values)
points = 100 * values.mean(axis=0)
ci = np.quantile(boot, [0.025, 0.975], axis=0)
report_path = CAP / 'effect_decomposition.csv'
report_bytes = report_path.read_bytes()
report = {r['effect']: r for r in csv.DictReader(report_bytes.decode().splitlines()) if r['model'] == 'llama31_8b' and r['benchmark'] == 'mmlu' and (r['method'] == 'SSV') and (float(r['alpha']) == 4)}
checks = []
for j, label in enumerate(labels):
    r = report[label]
    reported_point = float(r['estimate_pp'])
    reported_ci = [float(r['ci_lower_pp']), float(r['ci_upper_pp'])]
    difference = np.abs(ci[:, j] - reported_ci)
    assert abs(points[j] - reported_point) < 1e-10
    assert max(difference) < 0.15
    checks.append({'effect': label, 'independent_estimate_pp': float(points[j]), 'independent_ci_pp': ci[:, j].tolist(), 'reported_estimate_pp': reported_point, 'reported_ci_pp': reported_ci, 'max_ci_endpoint_difference_pp': float(max(difference))})
result = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'passed': True, 'scope': 'Llama3.1-8B SSV alpha4 MMLU; all14042 items and57 subjects, seeds42/43/44 averaged per item first', 'method': '10000 independent direct item-index paired resamples within each subject; seed20260926; no production statistic imports or compressed-pattern multinomial sampler', 'comparison_tolerance': 'Points1e-10pp; bootstrap endpoints0.15pp Monte Carlo comparison tolerance, not a scientific effect threshold', 'checks': checks, 'source_sha256': source_hashes, 'report_sha256': hashlib.sha256(report_bytes).hexdigest(), 'audit_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'interpretation': 'Interpret effect direction and uncertainty from the computed checks.'}
(BASE / 'high_strength_effect_independent_audit.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: v for k, v in result.items() if k != 'source_sha256'}, indent=2))
