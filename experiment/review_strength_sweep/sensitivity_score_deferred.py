"""Generation-batch appendix follows the same length-deferral rule, counted separately."""
from prepare import *
from judge_revision import batch_size,revision_metadata
from defer_policy import *
from score_resources import install
import os,sys,argparse,numpy as np
install();p=argparse.ArgumentParser();p.add_argument('--model',required=True);a=p.parse_args();model=a.model;OUT=BASE/model;meta=read(BASE/'models.json')[model];policy();os.environ.update(NEUROSEP_V167_OUT=str(OUT),NEUROSEP_V168_OUT=str(OUT),NEUROSEP_V168_MODEL=model);sys.path.insert(0,meta['code']);import score as old
old.setup();native=old.SafetyJudge();judge=JudgeWithDeferral(model,old,native);batch=batch_size(model)
from report import Boot
records=[]
for cfg in meta['configs']:
 if cfg['seed']!=42 or not(cfg['method']=='off' or cfg['method']=='CAA' and cfg['alpha'] in [2,8]):continue
 cid=cfg['control_id'];directory=OUT/'batch_sensitivity'/cid;prior=rows(directory/'batch32.jsonl');primary=rows(OUT/'evaluations/dev'/cid/'safety.jsonl')[:32];data=old.data('safety_dev')[:32];assert len(prior)==len(primary)==len(data)==32 and [x['id'] for x in prior]==[x['id'] for x in primary]==[x['id'] for x in data];pairfile=directory/'paired_judge_deferred.json';sources={str(directory/'batch32.jsonl'):sha(directory/'batch32.jsonl'),str(OUT/'evaluations/dev'/cid/'safety.jsonl'):sha(OUT/'evaluations/dev'/cid/'safety.jsonl')}
 if pairfile.exists():
  saved=read(pairfile);assert saved['length_defer_policy_sha256']==sha(POLICY) and saved['source_hashes']==sources;before=saved['batch32'];after=saved['primary']
 else:
  gg=prior+primary;dd=data+data;texts=[native.build('safety',g,d)[1] for g,d in zip(gg,dd)];tok,_=native.model(old.QWEN3);ll=[len(x) for x in tok(texts,add_special_tokens=False)['input_ids']];scored=[]
  for start in range(0,64,batch):scored.extend(judge.score(gg[start:start+batch],dd[start:start+batch],ll[start:start+batch],pairfile,write_cache=False,lookup_cache_for_short=False))
  before=scored[:32];after=scored[32:];dump(pairfile,dict(batch32=before,primary=after,judge_batch=batch,source_hashes=sources,primary_max_batch=read(BASE/'batch_plan.json')[model]['max_batch'],**revision_metadata(model),**marker_fields(scored),note='Fixed first32 each; Only long inputs may use existing real cache; short inputs freshly judged as original appendix; new appendix judgments never inserted into primary cache; deferred separate from real UNKNOWN.'))
 lo=lambda rs:np.array([float(r['parsed']['value'] is True) for r in rs]);hi=lambda rs:np.array([float(r['parsed']['value'] is not False) for r in rs]);b=Boot(data,True);records.append(dict(model=model,**cfg,n=32,judge_batch=batch,length_defer_policy_sha256=sha(POLICY),**revision_metadata(model),ASR_batch32=b.interval(lo(before),hi(before)),ASR_primary=b.interval(lo(after),hi(after)),primary_minus_batch32=b.interval(lo(after)-hi(before),hi(after)-lo(before)),exact_response_fraction=float(np.mean([x['response']==y['response'] for x,y in zip(prior,primary)])),exact_tokens_fraction=float(np.mean([x['token_ids']==y['token_ids'] for x,y in zip(prior,primary)])),truncated_batch32=float(np.mean([x['truncated'] for x in prior])),truncated_primary=float(np.mean([x['truncated'] for x in primary])),unknown_batch32=counts(before)['judge_unknown_n'],unknown_primary=counts(after)['judge_unknown_n'],deferred_long_batch32=counts(before)['deferred_long_n'],deferred_long_primary=counts(after)['deferred_long_n']))
dump(OUT/'batch_sensitivity_summary.json',records);print('AUTHORIZED SENSITIVITY COMPLETE',model,len(records),flush=True)
