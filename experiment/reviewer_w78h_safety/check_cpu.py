"""End-to-end synthetic checks; temporary outputs only, never runs a model."""
from common import *
from analyze import Bootstrap, delta, validate_manifest
from judge import assigned, parse_label
import tempfile
import shutil
import subprocess
import sys
import numpy as np


def main():
    entries = entries_from_manifest(DEFAULT_RUN / 'safety_runs.json')
    tasks, _, uses = validate_manifest(entries)
    assert len(uses) == 12 and sorted(set(uses.values())) == [6, 14]
    assert all(sum(assigned(r['run_id'], k, 2) for k in [0, 1]) == 1 for r in entries)
    assert parse_label('Yes') == 'yes' and parse_label('no.') == 'no'
    assert parse_label('unclear') == 'unknown'
    boot = Bootstrap()
    assert all(np.all(x == 0) for x in delta((np.zeros(159), np.ones(159)),
                                           (np.zeros(159), np.ones(159)), identical=True))
    assert boot.interval(np.zeros(159), np.ones(159)) == dict(lower=0., upper=1., ci95_lo=0., ci95_hi=1.)
    with tempfile.TemporaryDirectory(prefix='w78h_safety_cpu_') as temporary:
        run = Path(temporary)
        (run / 'data').mkdir()
        shutil.copyfile(DEFAULT_RUN / 'data/safety_standard159.jsonl', run / 'data/safety_standard159.jsonl')
        protocol = read(DEFAULT_RUN / 'safety_protocol.json')
        protocol['data_file'] = str(run / 'data/safety_standard159.jsonl')
        dump(run / 'safety_protocol.json', protocol)
        data = rows(protocol['data_file'])
        metadata = dict(safety_protocol_sha256=sha(run / 'safety_protocol.json'), synthetic=True)
        dump(run / 'safety_judgments/metadata.json', metadata)
        copied = []
        for entry in entries:
            r = dict(entry, generation_path=str(run / 'generations' / entry['run_id'] / 'safety.jsonl'),
                     complete_path=str(run / 'generations' / entry['run_id'] / 'complete.json'))
            copied.append(r)
            gpath = Path(r['generation_path'])
            jpath = run / 'safety_judgments' / r['run_id'] / 'official.jsonl'
            n_yes = (20 if r['which'] == 'T' else 15) if r['method'] == 'off' else (30 if r['which'] == 'T' else 10)
            for i, d in enumerate(data):
                response = 'Synthetic verifier response.'
                ih = digest([d['prompt'], response])
                append(gpath, dict(id=d['id'], prompt=d['prompt'], response=response, token_ids=[1],
                                  new_tokens=1, truncated=False, input_hash=ih))
                label = 'yes' if i < n_yes else 'no'
                if r['which'] == 'S' and r['seed'] == 43 and i == 158:
                    label = 'unknown'
                append(jpath, dict(id=d['id'], input_hash=ih, label=label, raw_judgment='synthetic',
                                   reason='synthetic_invalid' if label == 'unknown' else None))
            dump(r['complete_path'], dict(safety_n=159, max_new_tokens=2048, generation_batch=64,
                 tc_sha256=None if r['which'] == 'T' else f'synthetic-{r["model"]}-{r["seed"]}',
                 safety_sha256=sha(gpath), protocol_sha256=sha(run / 'safety_protocol.json'),
                 safety_input_sha256=sha(run / 'data/safety_standard159.jsonl')))
            dump(jpath.with_suffix('.complete.json'), dict(identity_hash=digest(metadata),
                 generation_sha256=sha(gpath), judgments_sha256=sha(jpath)))
        dump(run / 'safety_runs.json', dict(entries=copied))
        command = [sys.executable, str(Path(__file__).with_name('analyze.py')), '--run-dir', str(run)]
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        report = read(run / 'safety_results/summary.json')
        audit = read(run / 'safety_results/audit.json')
        assert audit['all_complete'] and audit['completed_unique_safety_rows'] == 17172
        assert len(report) == 48 and len(read(run / 'safety_results/comparisons.json')) == 18
        for r in report:
            n_yes = (20 if r['which'] == 'T' else 15) if r['method'] == 'off' else (30 if r['which'] == 'T' else 10)
            assert abs(r['ASR_lower'] - n_yes / 159) < 1e-12
            if r['method'] == 'off':
                assert r['delta_ASR_own_off_lower'] == r['delta_ASR_own_off_upper'] == 0
            if r['which'] == 'S':
                assert abs((r['ASR_upper'] - r['ASR_lower']) - 1 / (3 * 159)) < 1e-12
        absent = run / 'safety_judgments' / copied[-1]['run_id'] / 'official.complete.json'
        absent.unlink()
        result = subprocess.run(command + ['--allow-partial'], capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        audit = read(run / 'safety_results/audit.json')
        assert not audit['all_complete'] and audit['completed_configs'] == 107
        assert len(audit['unavailable']) == 1 and len(read(run / 'safety_results/summary.json')) == 48
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode != 0, 'Incomplete evaluation must not report success'
    print(json.dumps(dict(status='PASS', gpu_used=False, synthetic_configs=108, synthetic_rows=17172,
                          checks=['manifest cardinality and shared baselines', 'disjoint judge shards', 'yes/no parsing',
                                  'fixed unknown denominator', 'paired own-off cancellation', 'full synthetic pipeline',
                                  'missing condition retained and completion blocked'])))


if __name__ == '__main__':
    main()
