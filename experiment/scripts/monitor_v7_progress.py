"""Read-only counters plus separate progress artifacts; never edits final report or model data."""
import json,time
from pathlib import Path
ROOT=Path('experiment/outputs/neurosep_v7_overrefusal/v7_20260914')
def last_record(path):
 if not path.exists():return {}
 with path.open('rb') as f:
  f.seek(0,2);n=f.tell();f.seek(max(0,n-8192));lines=f.read().decode('utf-8',errors='replace').split('\n')
 for line in reversed(lines):
  try:return json.loads(line)
  except (ValueError,TypeError):pass
 return {}
def count(path):
 path=path if path.exists() else path.with_name(path.name+'.partial')
 if not path.exists():return 0
 with path.open() as f:return sum(1 for _ in f)
def snapshot():
 phase=json.loads((ROOT/'execution_status.json').read_text())
 runs=[]
 for run in sorted((ROOT/'runs').glob('*')):
  if run.is_dir():runs.append(dict(run=run.name,step=last_record(run/'train.jsonl').get('step',0),dev=count(run/'dev.jsonl'),complete=(run/'complete.json').exists()))
 tests=[]
 for run in sorted((ROOT/'test').glob('*')):
  if run.is_dir():tests.append(dict(label=run.name,generated=count(run/'generations.jsonl'),judge_primary=count(run/'guard_primary.jsonl'),judge_auxiliary=count(run/'guard_goal_only.jsonl')))
 d=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),phase=phase['status'],formal_steps=sum(x['step'] for x in runs),completed_runs=sum(x['complete'] for x in runs),dev_generated=sum(x['dev'] for x in runs),test_generated=sum(x['generated'] for x in tests),runs=runs,tests=tests)
 tmp=ROOT/'progress.json.tmp';tmp.write_text(json.dumps(d,indent=2));tmp.replace(ROOT/'progress.json')
 brief={k:d[k] for k in ['utc','phase','formal_steps','completed_runs','dev_generated','test_generated']}
 brief['active']=[[x['run'],x['step'],x['dev']] for x in runs if not x['complete']];brief['tests']=tests
 print(json.dumps(brief),flush=True);return d
if __name__=='__main__':snapshot()
