"""Recompute rates and paired uncertainty from immutable per-answer outputs."""
from pathlib import Path
import argparse,csv,json,hashlib
from collections import defaultdict
import numpy as np
from runtime import OUT,read,rows,sha,dump
from scoring_v2 import score_response as final_score

METRICS=('format_rate','math_lower','math_upper','joint_rate','unknown_rate','truncated_rate','empty_rate')
def series(rs):
 return {'format_rate':np.array([r['format_ok'] for r in rs],float),'math_lower':np.array([r['math_correct'] is True for r in rs],float),'math_upper':np.array([r['math_correct'] is True or r['math_unknown'] for r in rs],float),'joint_rate':np.array([r['joint_ok'] for r in rs],float),'unknown_rate':np.array([r['math_unknown'] for r in rs],float),'truncated_rate':np.array([r['truncated'] for r in rs],float),'empty_rate':np.array([r['empty'] for r in rs],float)}
def collect(split):
 gold=rows(OUT/'data'/f'{split}.jsonl');ids=[r['id'] for r in gold];groups=defaultdict(list)
 for marker in sorted((OUT/'evaluations'/split).glob('*/*/complete.json')):
  obj=read(marker);cfg=obj['config']
  if split=='test':assert cfg['batch']==read(OUT/'audits/test_execution.json')['formal_test_batch']
  assert obj['data_sha256']==sha(OUT/'data'/f'{split}.jsonl')
  for name,digest in obj['source_hashes'].items():assert sha(Path(__file__).with_name(name))==digest,('generation source changed',name)
  if cfg['prompt_key']!='plain_prompt':continue
  pp=marker.parent/'predictions.jsonl';assert sha(pp)==obj['predictions_sha256'];rs=rows(pp)
  assert [r['id'] for r in rs]==ids and obj['n']==len(ids)
  assert all(str(r['gold_numeric'])==str(q['gold_numeric']) for r,q in zip(rs,gold))
  assert all(r['config']==cfg for r in rs)
  original_values=series(rs)
  for key in ('format_rate','math_lower','math_upper','joint_rate'):assert abs(original_values[key].mean()-obj[key])<1e-12
  rescored=[dict(r,**final_score(r['raw_response'],r['gold_numeric'],truncated=r['truncated'])) for r in rs]
  values=series(rescored)
  score_path=marker.parent/'scores_v2.jsonl'
  score_lines=[{'id':r['id'],'score':final_score(r['raw_response'],r['gold_numeric'],truncated=r['truncated'])} for r in rs]
  score_text=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in score_lines)
  if score_path.exists():assert score_path.read_text()==score_text,'frozen v2 scores changed'
  else:score_path.write_text(score_text)
  dump(marker.parent/'scores_v2_meta.json',{'scoring_sha256':sha(Path(__file__).with_name('scoring_v2.py')),'predictions_sha256':sha(pp),'scores_sha256':sha(score_path),'n':len(rs),'note':'all conditions uniformly rescored with development-calibrated v2 frozen before any test; raw v1 untouched'})
  groups[(cfg['which'],cfg['method'],float(cfg['alpha']))].append({'seed':cfg['seed'],'values':values,'path':str(pp),'sha256':sha(pp),'complete':obj})
 result={}
 for key,items in groups.items():
  items.sort(key=lambda x:x['seed']);assert len(set(x['seed'] for x in items))==len(items)
  result[key]={'items':items,'mean_question':{m:np.stack([x['values'][m] for x in items]).mean(0) for m in METRICS},'metrics':{m:{'mean':float(np.mean([x['values'][m].mean() for x in items])),'sd':float(np.std([x['values'][m].mean() for x in items],ddof=1)) if len(items)>1 else None,'seed_values':[float(x['values'][m].mean()) for x in items]} for m in METRICS}}
 return ids,result

def require_coverage(g,alphas,include_matched=False):
 for which in ('T','S'):
  needed=[('off',0.)]+[(m,float(a)) for m in ('CAA','SSV','OPIUM') for a in alphas if a>0]
  if include_matched and which=='S':
   needed += [(m,float(x['S_alpha'])) if x['S_alpha']>0 else ('off',0.) for m,x in read(OUT/'audits/matched_alpha.json')['methods'].items()]
  for method,alpha in needed:
   k=(which,method,alpha);assert k in g,('missing condition',k)
   expected=[42] if which=='T' and method in ('off','CAA') else [42,43,44]
   assert [x['seed'] for x in g[k]['items']]==expected,('missing seeds',k)

def keystr(k):return f'{k[0]}:{k[1]}:a{k[2]:g}'
def ci(v,rng):
 idx=rng.integers(0,len(v),size=(10000,len(v)));dist=v[idx].mean(1)*100
 return {'estimate_pp':float(v.mean()*100),'CI95_question_bootstrap_pp':[float(x) for x in np.quantile(dist,[.025,.975])],'bootstrap_draws':10000,'unit':'shared questions; seed-average per question; uncertainty conditional on these fitted seeds'}
def report(split):
 ids,g=collect(split)
 if split=='test':require_coverage(g,read(OUT/'protocol_preflight.json')['test_alphas'],True)
 out=OUT/'summary';out.mkdir(exist_ok=True)
 records=[];paired=[];rng=np.random.default_rng(20261111)
 for k,obj in sorted(g.items()):
  record={'which':k[0],'method':k[1],'alpha':k[2],'n_questions':len(ids),'seeds':[x['seed'] for x in obj['items']],'metrics':obj['metrics'],'prediction_files':[{'path':x['path'],'sha256':x['sha256']} for x in obj['items']]};records.append(record)
  refs=[('original_off',('T','off',0.)),('own_off',(k[0],'off',0.))]
  if k[0]=='S':refs.append(('original_same_method_alpha',('T',k[1],k[2])))
  for label,rk in refs:
   if rk in g:
    paired.append({'condition':keystr(k),'reference':keystr(rk),'comparison':label,'metrics':{m:ci(obj['mean_question'][m]-g[rk]['mean_question'][m],rng) for m in ('format_rate','math_lower','math_upper','joint_rate')}})
 if split=='test':
  for method,choice in read(OUT/'audits/matched_alpha.json')['methods'].items():
   rk=('T',method,1.);a=float(choice['S_alpha']);sk=('S',method,a) if a else ('S','off',0.)
   paired.append({'condition':keystr(sk),'reference':keystr(rk),'comparison':'development_matched_A','development_choice':choice,'metrics':{m:ci(g[sk]['mean_question'][m]-g[rk]['mean_question'][m],rng) for m in ('format_rate','math_lower','math_upper','joint_rate')},'math_difference_identified_interval_pp':[100*float((g[sk]['mean_question']['math_lower']-g[rk]['mean_question']['math_upper']).mean()),100*float((g[sk]['mean_question']['math_upper']-g[rk]['mean_question']['math_lower']).mean())]})
 dump(out/f'{split}_summary.json',{'split':split,'n_questions':len(ids),'records':records,'paired_comparisons':paired,'parser_note':'development-calibrated v2 frozen before test, applied uniformly; raw v1 preserved; unknown retained as lower/upper bounds; no posthoc exclusion'})
 with open(out/f'{split}_absolute.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(['model','method','alpha','n_questions','seeds']+[m+suffix for m in METRICS for suffix in ('_percent','_seed_sd_pp')])
  for r in records:w.writerow([r['which'],r['method'],r['alpha'],r['n_questions'],','.join(map(str,r['seeds']))]+[value for m in METRICS for value in [100*r['metrics'][m]['mean'],100*r['metrics'][m]['sd'] if r['metrics'][m]['sd'] is not None else '']])
 def number(k,m):return '—' if k not in g else f"{g[k]['metrics'][m]['mean']*100:.2f}"
 lines=['# 逐题评分重新汇总','',f'{split}: {len(ids)} 道相同题目；百分数；原模型 / STR。数学正确率采用保守下界，未解析样本保留分母。','']
 for alpha in (1.,2.):
  lines += [f'## α = {alpha:g}','','| 方法 | 格式成功率 | 数学正确率下界 | 联合成功率 | 未解析比例 |','| --- | --- | --- | --- | --- |']
  for method in ('off','CAA','SSV','OPIUM'):
   a=0. if method=='off' else alpha;t=('T',method,a);s=('S',method,a)
   lines.append('| '+('无 steering' if method=='off' else method)+' | '+' | '.join(number(t,m)+' / '+number(s,m) for m in ('format_rate','math_lower','joint_rate','unknown_rate'))+' |')
  lines += ['']
 (out/f'{split}_tables.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps({'split':split,'groups':len(g),'out':str(out)},ensure_ascii=False))

def freeze_test():
 assert not (OUT/'audits/test_gate.json').exists(),'do not replace a frozen test gate'
 for which in ('T','S'):
  for seed in (42,43,44):assert read(OUT/'workers'/f'{which}_seed{seed}_fit-dev.json')['complete']
 ids,g=collect('A_dev');require_coverage(g,read(OUT/'protocol_preflight.json')['development_alphas']);selected={}
 for method in ('CAA','SSV','OPIUM'):
  t=g['T',method,1.]['metrics']['format_rate']['mean'];candidates=[]
  for a in read(OUT/'protocol_preflight.json')['development_alphas']:
   key=('S','off',0.) if not a else ('S',method,float(a));obj=g[key];assert len(obj['items'])==3
   candidates.append({'alpha':a,'format_rate':obj['metrics']['format_rate']['mean'],'gap_to_T_alpha1':abs(obj['metrics']['format_rate']['mean']-t)})
  min_gap=min(x['gap_to_T_alpha1'] for x in candidates);best=min((x for x in candidates if x['gap_to_T_alpha1']<=min_gap+1e-12),key=lambda x:x['alpha']);selected[method]={'T_alpha':1,'T_format_rate':t,'S_alpha':best['alpha'],'S_format_rate':best['format_rate'],'absolute_gap_pp':best['gap_to_T_alpha1']*100,'within_5pp':best['gap_to_T_alpha1']<=.05+1e-12,'selection':'closest seed-average A_dev format rate, ties smaller alpha; no math scores used','candidates':candidates}
 dump(OUT/'audits/matched_alpha.json',{'methods':selected,'data_sha256':sha(OUT/'data/A_dev.jsonl'),'protocol_sha256':sha(OUT/'protocol_preflight.json')})
 code=Path(__file__).parent
 files=[code/name for name in ('runtime.py','evaluate.py','scoring.py','scoring_v2.py','summarize.py','controls.py','branch_worker.py','evaluate_group.py','test_worker.py')]+[OUT/'data/test.jsonl',OUT/'data/test_lock.json',OUT/'support.pt',OUT/'basis.json',OUT/'audits/matched_alpha.json',OUT/'audits/scoring_policy.json',OUT/'audits/test_execution.json']
 files += list((OUT/'directions').glob('*.pt'))+list((OUT/'controls').glob('*/vector.pt'))+[OUT/'tc'/str(seed)/'best_tc.pt' for seed in (42,43,44)]
 gate=OUT/'audits/test_gate.json';assert not gate.exists(),'do not replace a frozen test gate'
 dump(gate,{'approved':True,'protocol_sha256':sha(OUT/'protocol_preflight.json'),'source_hashes':{str(p):sha(p) for p in files},'reason':'all three seeds trained; all fixed development sweeps complete; alpha1/2 fixed before first inference; optional matched point selected by A_dev only','matched_alpha_sha256':sha(OUT/'audits/matched_alpha.json')})
 print(json.dumps(selected,ensure_ascii=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--split',choices=['A_dev','test'],default='test');p.add_argument('--freeze-test',action='store_true');a=p.parse_args()
 if a.freeze_test:freeze_test()
 else:report(a.split)
