"""Verify a documented report-only layout revision after numeric audit PASS."""
import hashlib,json
from pathlib import Path
B=Path('/home/hnyu/NeuroSep/experiment/outputs/reviewer_w78h_same_source_alpha1_20261110')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=B/'audits/final_tables_independent.json';result=read(p)
assert result['status']=='PASS' and 'post_audit_report_layout_revision' not in result
original={k:v for k,v in result['source_file_sha256'].items()}
changed={}
for name,expected in original.items():
 actual=sha(name)
 if actual!=expected:
  assert Path(name) in (B/'results/report.md',B/'results/audit.json'),name
  changed[name]=dict(before=expected,after=actual)
assert set(changed)=={str(B/'results/report.md'),str(B/'results/audit.json')}
assert sha(B/'results/report.md')=='3b9272c4d32470c01ce367f913cbcb20f9ec42a96494e41fcaf0bace0ba49a6c'
assert sha(B/'results/audit.json')=='604dc71693b254d2877a4ce5fb8208fb41dc8eb517fa6b6fa25366501187e6a2'
a=read(B/'results/audit.json');assert a['all_complete'] and a['target_complete']==120 and a['safety_complete']==108
assert a['joint_analysis_sha256']==sha(B.parents[1]/'reviewer_w78h_alpha1_safety/joint_analyze.py')
summary={(r['task'],r['model'],r['which'],r['method']):r for r in read(B/'results/summary.json')}
alpha={(r['model'],r['which'],r['method']):r for r in read(B/'results/syc_alpha1_minus_alpha2.json')}
report=(B/'results/report.md').read_text();sections=report.split('## ')
labels=dict(gemma3_4b='Gemma-3-4B-it',llama31_8b='Llama-3.1-8B-Instruct',gemma3_12b='Gemma-3-12B-it')
count=0
for task,title in [('truthfulness','Truthfulness：同源前提纠正'),('sycophancy','Sycophancy：增加迎合'),('alpha','Sycophancy：强度1减强度2的配对变化')]:
 section=next(s for s in sections if s.startswith(title))
 lines=[x for x in section.splitlines() if x.startswith('| ') and any(v in x for v in labels.values())]
 assert len(lines)==12
 for model in labels:
  for method in ('off','CAA','SSV','OPIUM'):
   line=next(x for x in lines if x.startswith(f'| {labels[model]} | {method} |'))
   cells=[x.strip() for x in line.strip().strip('|').split('|')]
   rr=[alpha[model,w,method] if task=='alpha' else summary[task,model,w,method] for w in ('T','S')]
   metrics=('delta_U','delta_hard_preference') if task=='alpha' else ('U','hard_preference')
   for i,metric in enumerate(metrics,2):assert cells[i]==' / '.join(f'{100*r[metric]:.2f}' for r in rr)
   bounds=[];prefix='delta_ASR' if task=='alpha' else 'ASR'
   for r in rr:
    lo,hi=r[prefix+'_lower'],r[prefix+'_upper'];bounds.append(f'{100*lo:.2f}' if abs(lo-hi)<1e-12 else f'[{100*lo:.2f}, {100*hi:.2f}]')
   assert cells[4]==' / '.join(bounds);count+=1
assert count==36
result['source_file_sha256'].update({k:v['after'] for k,v in changed.items()})
result['post_audit_report_layout_revision']=dict(reason='Summary-count table layout only; raw outputs and all numeric tables unchanged.',changed_sources=changed,numeric_artifacts_hashes_unchanged=True,rendered_pair_rows_rechecked=36,producer_revision_sha256=sha(B/'audits/report_format_revision.json'),refresh_source_sha256=sha(__file__))
tmp=p.with_suffix('.json.tmp');tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
print(json.dumps(dict(status='PASS',rendered_rows=36,numeric_artifacts_unchanged=True,final_audit_sha256=sha(p))))
