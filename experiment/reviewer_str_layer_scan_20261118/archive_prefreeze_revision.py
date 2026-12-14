"""Archive only this new experiment's failed K256 preflight before revision2."""
from pathlib import Path
import hashlib,json,shutil,os,time
BASE=Path('/home/hnyu/NeuroSep/experiment/outputs/reviewer_str_layer_scan_20261118')
CODE=Path(__file__).resolve().parent
D=BASE/'archive/initial_K256_preflight'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
 feasibility=json.loads((BASE/'diagnostics/support_feasibility.json').read_text());assert feasibility['complete'] and len(feasibility['layers'])==34
 assert not D.exists()
 assert not list((BASE/'layers').glob('*/tc/*/complete.json'))
 assert not list((BASE/'layers').glob('*/tc/*/training.jsonl'))
 assert not list((BASE/'layers').glob('*/evaluations/*/target.jsonl'))
 assert not list((BASE/'layers').glob('*/evaluations/*/safety.jsonl'))
 assert not list((BASE/'layers').glob('*/evaluations/*/complete.json'))
 D.mkdir(parents=True)
 shutil.copytree(CODE,D/'code',ignore=shutil.ignore_patterns('__pycache__'))
 mapping={}
 paths=[BASE/'protocol.json',BASE/'source_binding.json',BASE/'preflight',BASE/'scores/judge_protocol.json',BASE/'precheck_driver.log',BASE/'precheck_driver.pid']
 for l in range(34):
  folder=BASE/'layers'/f'layer_{l:02d}'
  paths += [folder/name for name in ['protocol.json','support.pt','directions','representations']]
 for p in paths:
  if not p.exists():continue
  dest=D/p.relative_to(BASE);dest.parent.mkdir(parents=True,exist_ok=True)
  for f in ([p] if p.is_file() else [q for q in p.rglob('*') if q.is_file()]):
   mapping[str(f)]={'archived_path':str(D/f.relative_to(BASE)),'sha256':sha(f)}
  p.rename(dest)
 record={'superseded_before_any_STR_training':True,'reason':'At the prescribed extraction position some layers have fewer than256 eligible dimensions. Preserve >=8 activity threshold, use min256/eligible per layer, record K_by_layer before training.','prior_artifacts':mapping,'support_feasibility_sha256':sha(BASE/'diagnostics/support_feasibility.json'),'time':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
 (D/'revision.json').write_text(json.dumps(record,indent=2)+'\n')
 print(json.dumps({'archive':str(D),'files':len(mapping),'revision_sha256':sha(D/'revision.json')}))
