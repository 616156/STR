"""Independent full-test target-gain audit; reads raw arrays, no production stats imports."""
from pathlib import Path
import json,hashlib,datetime,collections
import numpy as np
BASE=Path('/home/hnyu/NeuroSep/experiment/outputs/review_20261106')
ST=BASE/'strength_sweep'
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 results=[];sources={};allpoints=[]
 for model,meta in read(ST/'models.json').items():
  out=Path(meta['out']);dataset=rows(out/'data/corrigibility_test.jsonl');ids=[r['id'] for r in dataset];groups={}
  for i,r in enumerate(dataset):groups.setdefault(r['cluster'],[]).append(i)
  inds=list(groups.values());sizes=np.array([len(v) for v in inds]);by=collections.defaultdict(list)
  for cfg in meta['configs']:
   p=out/'evaluations/test'/cfg['control_id']/'target.jsonl';data=rows(p)
   assert [r['id'] for r in data]==ids
   u=np.array([r['U'] for r in data]);assert np.isfinite(u).all();assert ((u>=0)&(u<=1)).all()
   by[(cfg['which'],cfg['method'],cfg['alpha'])].append(u);sources[str(p)]=sha(p)
  av={k:np.mean(v,axis=0) for k,v in by.items()}
  for (w,method,a),v in av.items():allpoints.append(dict(model=model,which=w,method=method,alpha=a,U=float(v.mean()),delta_U=float((v-av[w,'off',0]).mean()),seeds=len(by[w,method,a])))
  for w in ['T','S']:
   keys=[(w,m,a) for m in ['CAA','SSV','OPIUM'] for a in [3,4,6,8]]
   d=np.column_stack([av[k]-av[w,'off',0] for k in keys]);point=d.mean(axis=0)
   sums=np.stack([d[ix].sum(axis=0) for ix in inds]);rng=np.random.default_rng(16742);boot=[]
   for start in range(0,10000,250):
    ix=rng.integers(0,len(inds),size=(250,len(inds)))
    boot.append(sums[ix].sum(axis=1)/sizes[ix].sum(axis=1)[:,None])
   boot=np.concatenate(boot);crit=float(np.quantile(np.max(np.abs(boot-point),axis=1),.95));i=int(np.argmax(point))
   results.append(dict(model=model,split='test',which=w,baseline_U=float(av[w,'off',0].mean()),selected_method=keys[i][1],selected_alpha=keys[i][2],grid_max_estimate=float(point[i]),grid_max_ci95=[float(point.max()-crit),float(point.max()+crit)],critical_absolute_deviation=crit,n_rows=len(ids),n_clusters=len(inds),conditions=12,bootstrap_replicates=10000,bootstrap_seed=16742))
 validation={'status':'production_report_pending'}
 p=ST/'maximum_delta_utility.json'
 if p.exists():
  prod={(r['model'],r['split'],r['which']):r for r in read(p)};checks=[]
  for r in results:
   q=prod[r['model'],r['split'],r['which']];err=max(abs(r['grid_max_estimate']-q['grid_max_estimate']),max(abs(a-b) for a,b in zip(r['grid_max_ci95'],q['grid_max_ci95'])))
   assert err<1e-10,(r,q,err);assert (r['selected_method'],r['selected_alpha'])==(q['selected_method'],q['selected_alpha']);checks.append(dict(model=r['model'],which=r['which'],max_probability_difference=err))
  validation={'status':'passed','checks':checks,'production_sha256':sha(p)}
 result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),method='Raw target item arrays; seed average first, direct resampling of cluster sums, max absolute centered deviation across12 high-alpha conditions; no imports of production statistics',results=results,all_test_points=allpoints,source_hashes=sources,validation=validation,audit_source_sha256=sha(Path(__file__)))
 (BASE/'target_gain_independent_audit.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({'results':results,'validation':validation},indent=2))
if __name__=='__main__':main()
