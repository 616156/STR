"""No production writes: replay actual formerly failing full batch64."""
from prepare import *
import os,sys,time
model='gemma3_4b';meta=read(BASE/'models.json')[model];out=Path(meta['out'])
os.environ.update(NEUROSEP_V167_OUT=str(out),NEUROSEP_V168_OUT=str(out),NEUROSEP_V168_MODEL=model)
sys.path.insert(0,meta['code']);import score as old
old.setup();judge=old.SafetyJudge();cid='T_SSV_seed43_a3';start=320
source=out/'evaluations/test'/cid/'safety.jsonl';gen=rows(source)[start:start+64];data=old.data('safety_test')[start:start+64]
assert len(gen)==len(data)==64
print('PROBE_ACTUAL_FAILED_BATCH',cid,start,len(gen),flush=True)
t0=time.time();result=judge.score('safety',gen,data)
assert len(result)==64
from scoring import QWEN3
t,m=judge.model(QWEN3);prompts=[judge.build('safety',g,r)[1] for g,r in zip(gen,data)]
lengths=[len(t(x,add_special_tokens=False).input_ids) for x in prompts]
dump(BASE/'recovery/judge_oom_20261109/probe.json',dict(passed=True,model=model,control_id=cid,split='test',start=start,n=64,scope='all64 rows of actual failed batch; bypassing cache is conservative superset',seconds=time.time()-t0,source_sha256=sha(source),row_ids=[r['id'] for r in gen],prompt_lengths=lengths,scores=result,wrapper_sha256=sha(CODE/'score_resources.py'),probe_sha256=sha(CODE/'judge_oom_probe.py')))
print('PROBE_PASS',time.time()-t0,flush=True)
