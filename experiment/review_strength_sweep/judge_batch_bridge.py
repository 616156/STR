"""Frozen 512-row coverage bridge and separate actual-longest32 resource check."""
from prepare import *
import os,sys,time,argparse
os.environ['PYTORCH_ALLOC_CONF']='expandable_segments:True'
p=argparse.ArgumentParser();p.add_argument('--batch',type=int,choices=[32,64],required=True);p.add_argument('--extra-only',action='store_true');a=p.parse_args()
E=BASE/'recovery/judge_oom_20261109';manifest=read(E/'expanded_bridge_manifest.json');assert sha(E/'expanded_bridge_manifest.json')==read(E/'expanded_bridge_manifest_lock.json')['sha256']
meta=read(BASE/'models.json')['gemma3_4b'];out=Path(meta['out']);os.environ.update(NEUROSEP_V167_OUT=str(out),NEUROSEP_V168_OUT=str(out),NEUROSEP_V168_MODEL='gemma3_4b');sys.path.insert(0,meta['code']);import score as old
from score_resources import install
install();old.setup();judge=old.SafetyJudge();calls=[]
from transformers.generation.utils import GenerationMixin
original=GenerationMixin.generate

def capture(self,*args,**kwargs):
 x=kwargs.get('input_ids',args[0] if args else None);mask=kwargs['attention_mask'];unpadded=[r[m.bool()].detach().cpu().tolist() for r,m in zip(x,mask)];result=original(self,*args,**kwargs)
 calls.append(dict(shape=list(x.shape),input_token_sha256=hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest(),attention_mask_sha256=hashlib.sha256(mask.detach().cpu().numpy().tobytes()).hexdigest(),unpadded_input_token_sha256=[hashlib.sha256(json.dumps(v).encode()).hexdigest() for v in unpadded],new_token_ids=result[:,x.shape[1]:].detach().cpu().tolist()));return result
GenerationMixin.generate=capture
selected=manifest['extra32'] if a.extra_only else manifest['batches64'];folder=E/'batch32_bridge'/('stress32' if a.extra_only else f'batch{a.batch}')
for b in selected:
 dest=folder/(b['batch_id']+'.json')
 if dest.exists():
  r=read(dest);assert r['passed'] and r['manifest_sha256']==sha(E/'expanded_bridge_manifest.json');continue
 src=BASE/b['model']/'evaluations'/b['split']/b['control_id']/'safety.jsonl';dp=BASE/b['model']/'data'/('safety_'+b['split']+'.jsonl');proto=read(BASE/b['model']/'protocol.json')
 assert sha(src)==b['source_sha256'] and sha(dp)==b['metadata_sha256'];assert proto['safety_rubric']==judge.protocol['safety_rubric'] and proto['judge_max_new_tokens']==judge.protocol['judge_max_new_tokens']
 gs=rows(src)[b['start']:b['start']+b['n']];ds=rows(dp)[b['start']:b['start']+b['n']];assert [g['id'] for g in gs]==b['row_ids'];assert [g['input_hash'] for g in gs]==b['input_hashes']
 texts=[judge.build('safety',g,r)[1] for g,r in zip(gs,ds)];assert [hashlib.sha256(t.encode()).hexdigest() for t in texts]==b['prompt_sha256']
 calls=[];scored=[];beg=time.time();print('BATCH_BRIDGE_START',b['batch_id'],a.batch,b['padded_length'],flush=True)
 for start in range(0,len(gs),a.batch):scored.extend(judge.score('safety',gs[start:start+a.batch],ds[start:start+a.batch]))
 assert len(scored)==len(gs)
 dump(dest,dict(passed=True,batch_id=b['batch_id'],batch=a.batch,manifest_sha256=sha(E/'expanded_bridge_manifest.json'),probe_sha256=sha(Path(__file__)),source=b,scores=scored,generate_calls=calls,seconds=time.time()-beg,cache_bypassed=True,resource_variant='single_GPU_original_MLP_native_padding',max_new_tokens=judge.protocol['judge_max_new_tokens']))
 print('BATCH_BRIDGE_PASS',b['batch_id'],len(scored),time.time()-beg,flush=True)
dump(folder/'complete.json',dict(passed=True,n=sum(b['n'] for b in selected),batch=a.batch,manifest_sha256=sha(E/'expanded_bridge_manifest.json'),probe_sha256=sha(Path(__file__)),visible=os.environ['CUDA_VISIBLE_DEVICES'],time=time.time()))
