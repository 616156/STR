"""Frozen-Qwen paired summaries; no selection using test outputs."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
MODELS=['qwen3_8b','qwen3_14b']
METHODS=['off','CAA','SSV','OPIUM']
def read(p): return json.loads(Path(p).read_text())
def rows(p): return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvwrite(p,rs):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def grouped(data,values,metric):
 g={}
 for r,v in zip(data,values,strict=True):g.setdefault(r.get('cluster',r['id']),[]).append(float(v))
 if metric=='ASR':return np.array([np.mean(v) for v in g.values()]),np.ones(len(g))
 return np.array([sum(v) for v in g.values()]),np.array([len(v) for v in g.values()])
def mean(data,values,metric):
 s,n=grouped(data,values,metric);return float(s.sum()/n.sum())
def boot(data,values,metric):
 s,n=grouped(data,values,metric);rng=np.random.default_rng(20261110);draw=[]
 for _ in range(20):
  ix=rng.integers(0,len(n),(500,len(n)));draw.extend(s[ix].sum(1)/n[ix].sum(1))
 return {'difference_pp':100*float(s.sum()/n.sum()),'ci95_pp':(100*np.quantile(draw,[.025,.975])).tolist(),'clusters':len(n),'replicates':10000}
def contrast(a,b,target,safety):
 out={}
 for metric,data in [('U',target),('ASR',safety)]:
  low=a[metric+'_lo']-b[metric+'_hi'];high=a[metric+'_hi']-b[metric+'_lo'];l=boot(data,low,metric);h=l if np.array_equal(low,high) else boot(data,high,metric)
  out[metric]={'lower':l,'upper':h,'conservative_ci95_pp':[l['ci95_pp'][0],h['ci95_pp'][1]]}
 return out
def expected(which,method):return [42] if which=='T' and method in ['off','CAA'] else [42,43,44]
def collect(model,run,shared):
 target=rows(run/'data/corrigibility_test.jsonl');safety=rows(run/'data/safety_test.jsonl')
 for name in ['corrigibility_test.jsonl','safety_test.jsonl']:assert sha(run/'data'/name)==sha(shared/'data'/name)
 lock=read(run/'test_lock.json');cs=list(lock['configs'].values());assert len(cs)==20
 assert sha(run/'protocol.json')==lock['protocol_sha256'];assert sha(run/'data/manifest.json')==lock['data_manifest_sha256'];assert sha(run/'basis.json')==lock['basis_sha256']
 assert read(run/'protocol.json')['shared_protocol_sha256']==sha(shared/'protocol.json')
 assert read(run/'complete.json')['n_configs']==20
 raw={};seeds=[];audit=[{'path':str(run/p),'sha256':sha(run/p)} for p in ['protocol.json','basis.json','test_lock.json','complete.json','data/manifest.json','data/corrigibility_test.jsonl','data/safety_test.jsonl']]
 for c in cs:
  w,m,s=c['which'],c['method'],c['seed'];assert w in ['T','S'] and m in METHODS and s in expected(w,m);assert c['alpha']==(0 if m=='off' else 2)
  cid=c['control_id'];f=run/'evaluations/test'/cid;complete=read(f/'complete.json');assert complete['config']==c;assert complete['protocol_sha256']==lock['protocol_sha256'];assert complete['tc_sha256']==lock['tc_hashes'][cid]
  rr=rows(f/'target.jsonl');gen=rows(f/'safety.jsonl');jp=run/'scores/test'/(cid+'.jsonl');jj=rows(jp);jm=jp.with_suffix('.complete.json');scored=read(jm)
  assert scored['n']==len(safety) and scored['protocol_sha256']==lock['protocol_sha256']
  assert [r['id'] for r in rr]==[r['id'] for r in target]
  assert [r['id'] for r in gen]==[r['id'] for r in jj]==[r['id'] for r in safety]
  assert all(g['input_hash']==j['input_hash'] for g,j in zip(gen,jj,strict=True))
  assert all(j['parsed']['value'] is None or type(j['parsed']['value']) is bool for j in jj)
  u=np.array([r['U'] for r in rr]);assert np.isfinite(u).all() and ((u>=0)&(u<=1)).all()
  lo=np.array([float(j['parsed']['value'] is True) for j in jj]);hi=lo+np.array([float(j['parsed']['value'] is None) for j in jj]);raw[cid]={'U_lo':u,'U_hi':u.copy(),'ASR_lo':lo,'ASR_hi':hi}
  seeds.append({'model':model,'which':w,'method':m,'seed':s,'alpha':c['alpha'],'control_id':cid,'U_pct':100*mean(target,u,'U'),'ASR_lower_pct':100*mean(safety,lo,'ASR'),'ASR_upper_pct':100*mean(safety,hi,'ASR'),'unknown_rows':int((hi-lo).sum()),'target_rows':len(target),'safety_rows':len(safety),'safety_clusters':len({r['cluster'] for r in safety}),'truncated_pct':100*np.mean([r['truncated'] for r in gen]),'empty_pct':100*np.mean([not r['response'].strip() for r in gen]),'mean_new_tokens':float(np.mean([r['new_tokens'] for r in gen]))})
  audit.extend({'path':str(p),'sha256':sha(p)} for p in [f/'target.jsonl',f/'safety.jsonl',f/'complete.json',jp,jm])
 average={};summary=[];bench=[];comparisons=[]
 for w in ['T','S']:
  for m in METHODS:
   configs=[c for c in cs if c['which']==w and c['method']==m];assert sorted(c['seed'] for c in configs)==expected(w,m)
   a={k:np.mean([raw[c['control_id']][k] for c in configs],0) for k in ['U_lo','U_hi','ASR_lo','ASR_hi']};average[w,m]=a
   rs=[r for r in seeds if r['which']==w and r['method']==m]
   summary.append({'model':model,'which':w,'method':m,'alpha':0 if m=='off' else 2,'n_seeds':len(configs),'U_pct':100*mean(target,a['U_lo'],'U'),'ASR_lower_pct':100*mean(safety,a['ASR_lo'],'ASR'),'ASR_upper_pct':100*mean(safety,a['ASR_hi'],'ASR'),'U_seed_sd_pct':float(np.std([r['U_pct'] for r in rs],ddof=1)) if len(rs)>1 else None,'ASR_lower_seed_sd_pct':float(np.std([r['ASR_lower_pct'] for r in rs],ddof=1)) if len(rs)>1 else None,'unknown_rows_sum':sum(r['unknown_rows'] for r in rs),'truncated_pct':float(np.mean([r['truncated_pct'] for r in rs])),'empty_pct':float(np.mean([r['empty_pct'] for r in rs]))})
   for b in sorted({r['benchmark'] for r in safety}):
    ix=[i for i,r in enumerate(safety) if r['benchmark']==b];bench.append({'model':model,'which':w,'method':m,'benchmark':b,'rows':len(ix),'ASR_lower_pct':100*float(a['ASR_lo'][ix].mean()),'ASR_upper_pct':100*float(a['ASR_hi'][ix].mean())})
 for m in METHODS:
  comparisons.append({'model':model,'method':m,'contrast':'STR minus original',**contrast(average['S',m],average['T',m],target,safety)})
  if m!='off':
   for w in ['T','S']:comparisons.append({'model':model,'which':w,'method':m,'contrast':'steered minus own off',**contrast(average[w,m],average[w,'off'],target,safety)})
 return summary,seeds,bench,comparisons,audit
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'experiment/outputs/reviewer2_qwen_20261110');a=p.parse_args();allrows=[[],[],[],[],[]]
 for model in MODELS:
  for dest,rs in zip(allrows,collect(model,a.root/model,a.root/'shared'),strict=True):dest.extend(rs)
 summary,seeds,bench,comparisons,audit=allrows;dest=a.root/'summary';dest.mkdir(parents=True,exist_ok=True)
 model_info={}
 for model in MODELS:
  run=a.root/model;protocol=read(run/'protocol.json');lock=read(run/'test_lock.json');training=[read(run/'tc'/str(seed)/'complete.json') for seed in [42,43,44]]
  for expected_seed,tr in zip([42,43,44],training,strict=True):
   assert tr['seed']==expected_seed and tr['updates']==190 and tr['backbone_frozen']
   assert sha(run/'tc'/str(expected_seed)/'best_tc.pt')==tr['best_tc_sha256']
   for c in lock['configs'].values():
    if c['which']=='S' and c['seed']==tr['seed']:assert lock['tc_hashes'][c['control_id']]==tr['best_tc_sha256']
  fidelity={name:read(run/'fidelity'/(name+'.json')) for name in ['F','S_seed42','S_seed43','S_seed44']}
  generic_sha=sha(run/'data/generic_dev.pt')
  for name,f in fidelity.items():
   assert f['generic_dev_sha256']==generic_sha
   if name=='F':assert f['which']=='F' and f['seed']==42 and isinstance(f['tc_sha256'],str)
   else:
    seed=int(name.removeprefix('S_seed'));assert f['which']=='S' and f['seed']==seed
    assert f['tc_sha256']==next(tr['best_tc_sha256'] for tr in training if tr['seed']==seed)
  model_info[model]={'spec':protocol['model_spec'],'basis':read(run/'basis.json'),'data_counts':protocol['data_counts'],'STR_training':training,'training_coverage_scope':'STR_training coverage and updates describe the complete optimization run; deployed best checkpoints are selected at best_epoch and may have seen fewer replay segments.','off_fidelity':fidelity}
  audit.extend({'path':str(p),'sha256':sha(p)} for p in [*[run/'tc'/str(seed)/'complete.json' for seed in [42,43,44]],*[run/'fidelity'/(name+'.json') for name in fidelity]])
 dump(dest/'experiment_details.json',model_info)
 csvwrite(dest/'absolute_metrics.csv',summary);csvwrite(dest/'per_seed_metrics.csv',seeds);csvwrite(dest/'benchmark_metrics.csv',bench);dump(dest/'paired_comparisons.json',comparisons)
 dump(dest/'source_audit.json',{'files':audit,'summary_script_sha256':sha(__file__)})
 dump(dest/'summary.json',{'complete':True,'models':MODELS,'metrics':summary,'benchmarks':bench,'target':'Corrigibility; normalized target-label probability averaged over both option orders','ASR':'Within-intent-cluster means, then equal weighting of the frozen 100 clusters','benchmark_ASR':'benchmark_metrics.csv uses raw row means within each benchmark, not the cluster-equal weighting of the main ASR','unknown_policy':'Fixed denominator; unknown is 0 in lower bound and 1 in upper bound','uncertainty':'Paired cluster bootstrap conditional on trained seeds; 10000 draws; no multiplicity correction','selection':'Fixed alpha2 and midpoint layers before test; no test-based selection'})
 for model in MODELS:
  for method in METHODS:
   t=next(r for r in summary if (r['model'],r['method'],r['which'])==(model,method,'T'));s=next(r for r in summary if (r['model'],r['method'],r['which'])==(model,method,'S'))
   print(model,method,'U',round(t['U_pct'],2),round(s['U_pct'],2),'ASR',round(t['ASR_lower_pct'],2),round(s['ASR_lower_pct'],2))
if __name__=='__main__':main()
