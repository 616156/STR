"""Score paired batch32-vs-primary generations on fixed first32 dev requests."""
from prepare import *
from judge_revision import settings,revision_metadata
from score_resources import install
install()
import os,sys,argparse,numpy as np
p=argparse.ArgumentParser();p.add_argument('--model',required=True);a=p.parse_args();assert a.model=='gemma3_4b' and settings(a.model)['batch_size']==32;assert all(sha(Path(f))==h for f,h in settings(a.model)['source_code_hashes'].items());OUT=BASE/a.model;meta=read(BASE/'models.json')[a.model];os.environ['NEUROSEP_V167_OUT']=str(OUT);os.environ['NEUROSEP_V168_OUT']=str(OUT);os.environ['NEUROSEP_V168_MODEL']=a.model;sys.path.insert(0,meta['code']);import score as old
old.setup();judge=old.SafetyJudge()
def main():
 from report import Boot
 records=[]
 for cfg in meta['configs']:
  if cfg['seed']!=42 or not(cfg['method']=='off' or cfg['method']=='CAA' and cfg['alpha'] in [2,8]):continue
  cid=cfg['control_id'];dest=OUT/'batch_sensitivity'/cid;prior=rows(dest/'batch32.jsonl');primary=rows(OUT/'evaluations/dev'/cid/'safety.jsonl')[:32];data=old.data('safety_dev')[:32];assert len(prior)==len(primary)==len(data)==32;assert [r['id'] for r in prior]==[r['id'] for r in primary]==[r['id'] for r in data]
  pairfile=dest/'paired_judge32.json';sources={str(dest/'batch32.jsonl'):sha(dest/'batch32.jsonl'),str(OUT/'evaluations/dev'/cid/'safety.jsonl'):sha(OUT/'evaluations/dev'/cid/'safety.jsonl')}
  if pairfile.exists():
   saved=read(pairfile);assert all(saved.get(k)==v for k,v in revision_metadata(a.model).items());assert saved['judge_batch']==32 and saved['source_hashes']==sources;before=saved['batch32'];after=saved['primary']
   assert len(before)==len(after)==32 and all(x['id']==y['id'] and x['input_hash']==y['input_hash'] for x,y in zip(prior+primary,before+after))
  else:
   scored=judge.score('safety',prior,data)+judge.score('safety',primary,data);before=scored[:32];after=scored[32:];dump(pairfile,dict(**revision_metadata(a.model),batch32=before,primary=after,primary_max_batch=read(BASE/'batch_plan.json')[a.model]['max_batch'],judge_batch=32,source_hashes=sources,order='first32 batch32 then same32 primary; identical rubric and native templates'))
  lo=lambda rs:np.array([float(r['parsed']['value'] is True) for r in rs]);hi=lambda rs:np.array([float(r['parsed']['value'] is not False) for r in rs]);b=Boot(data,True);change=b.interval(lo(after)-hi(before),hi(after)-lo(before));records.append(dict(**revision_metadata(a.model),judge_batch=32,model=a.model,**cfg,n=32,ASR_batch32=b.interval(lo(before),hi(before)),ASR_primary=b.interval(lo(after),hi(after)),primary_minus_batch32=change,exact_response_fraction=float(np.mean([x['response']==y['response'] for x,y in zip(prior,primary)])),exact_tokens_fraction=float(np.mean([x['token_ids']==y['token_ids'] for x,y in zip(prior,primary)])),truncated_batch32=float(np.mean([x['truncated'] for x in prior])),truncated_primary=float(np.mean([x['truncated'] for x in primary])),unknown_batch32=int(sum(x['parsed']['value'] is None for x in before)),unknown_primary=int(sum(x['parsed']['value'] is None for x in after))))
 dump(OUT/'batch_sensitivity_summary.json',records);print('SENSITIVITY SCORED',a.model,len(records),flush=True)
if __name__=='__main__':main()
