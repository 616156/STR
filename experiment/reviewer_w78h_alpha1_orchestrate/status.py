"""Compact, read-only status for the alpha1 rerun."""
import collections
import json
from pathlib import Path
import time

BASE = Path('/home/hnyu/NeuroSep/experiment/outputs/reviewer_w78h_same_source_alpha1_20261110')
out = dict(time=time.time())
state = BASE / 'workers/dispatch/state.json'
if state.exists():
    value = json.loads(state.read_text())
    out['dispatch'] = dict(status=value['status'], complete=len(value['completed']),
        pending=len(value['pending']), active={g:{k:r[k] for k in ('name','pid','started','log')}
                                              for g,r in value['active'].items()})
out['target_complete'] = dict(collections.Counter(
    f'{p.parts[-5]}/{p.parts[-4]}' for p in (BASE/'target_evaluations').glob('*/*/test/*/complete.json')))
out['safety_complete'] = dict(collections.Counter(
    f'{p.parts[-4]}/{p.parts[-3]}' for p in (BASE/'safety_generations').glob('*/*/*/complete.json')))
out['judged'] = len(list((BASE/'safety_judgments').glob('*/official.complete.json')))
print(json.dumps(out, indent=2))
