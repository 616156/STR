"""Read-only watcher of V7 progress and child failures; never starts/stops models."""
import json,time
from pathlib import Path
root=Path('experiment/outputs/neurosep_v7_overrefusal/v7_20260914');last=None
while True:
 try:d=json.loads((root/'progress.json').read_text())
 except (OSError,json.JSONDecodeError):time.sleep(1);continue
 if d['utc']!=last:
  last=d['utc'];failures=[]
  with (root/'execution_ledger.jsonl').open() as stream:
   for line in stream:
    try:r=json.loads(line)
    except json.JSONDecodeError:continue
    if r['event']=='end' and r['exit_code']!=0:failures.append(r['tag'])
  tests={r['label']:[r['generated'],r['judge_primary'],r['judge_auxiliary']] for r in d['tests']}
  print(json.dumps(dict(utc=d['utc'],phase=d['phase'],test_generated=d['test_generated'],test_progress=tests,failed_jobs=failures)),flush=True)
  if failures:break
 if d['phase'] in ['FAILED','MODEL_EXPERIMENT_COMPLETE_QUALITY_REVIEW_PENDING']:break
 time.sleep(10)
