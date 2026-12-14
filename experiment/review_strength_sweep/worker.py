"""Resident-model worker. Original checkpoints and numerical controller paths retained."""
from pathlib import Path
import os,sys,json,time,math,hashlib,argparse,gc,types
from prepare import ROOT,BASE,read,rows,dump,sha
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--groups',required=True);p.add_argument('--phase',choices=['pilot','target_dev','bridge','full','sensitivity','longpilot','prefillpilot'],required=True);p.add_argument('--batch',type=int,default=256);p.add_argument('--methods',default='off,CAA,SSV,OPIUM');a=p.parse_args()
meta=read(BASE/'models.json')[a.model];OUT=Path(meta['out']);os.environ['NEUROSEP_V167_OUT']=str(OUT);os.environ['NEUROSEP_V168_OUT']=str(OUT);os.environ['NEUROSEP_V168_MODEL']=a.model
sys.path.insert(0,meta['code']);import evaluate as old
from core import *
from controls import vector_name
def rows(p):return [json.loads(line) for line in Path(p).open() if line.strip()]
from transformers import LogitsProcessor
class FiniteLogits(LogitsProcessor):
 def __init__(self):self.steps=0
 def __call__(self,ids,scores):
  if bool(torch.isnan(scores).any() | torch.isposinf(scores).any() | (~torch.isfinite(scores).any(-1)).any()):raise FloatingPointError('nonfinite generation logits: NaN, +Inf, or no finite choice')
  self.steps+=1
  if self.steps%256==0:print('DECODE',a.model,'steps',self.steps,'batch',scores.shape[0],'time',time.time(),flush=True)
  return scores
finite_guard=FiniteLogits()
old.setup();t,m,_=old.base_load('T');pair=None;support=torch.load(OUT/'support.pt',weights_only=True)
IDENTITY_FIELDS=['model','which','method','seed','alpha','control_id','source_control_id']
def identity(cfg):return {**cfg,'model':a.model,'source_control_id':cfg['control_id']}
def setvector(c,cfg):
 c.vector=None
 if cfg['method']!='off':
  if cfg['method']=='CAA':v=old.project(c,torch.load(old.direction_path(cfg['which'],cfg['seed']),weights_only=True)['CAA'].cuda(),old.binding()['b']).detach()
  else:v=torch.load(OUT/'controls'/vector_name(cfg['which'],cfg['seed'],cfg['method'])/'vector.pt',weights_only=True)['vector'].cuda()
  c.vector=v*cfg['alpha']
def addrow(path,r):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('a') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
@torch.inference_mode()
def generate(c,prompts,first=512,total=2048,audit=False):
 seqs=[old.chat(t,p) for p in prompts];ids,att=old.pad(t,seqs);c.reset_generation();c.audit_enabled=audit
 out=m.generate(input_ids=ids,attention_mask=att,max_new_tokens=first,do_sample=False,pad_token_id=t.pad_token_id,return_dict_in_generate=True,logits_processor=[finite_guard]);ys=out.sequences;new=ys[:,ids.shape[1]:].tolist();alive=[];records=[]
 for i,tokens in enumerate(new):
  end=next((j+1 for j,z in enumerate(tokens) if z in c.eos),None);records.append({'tokens':tokens[:end] if end is not None else tokens,'continued':end is None and len(tokens)>=first,'truncated':False})
  if records[-1]['continued']:alive.append(i)
 firstaudit=c.audit_summary();secondaudit=None
 if alive and total>first:
  idx=torch.tensor(alive,device=ids.device);cache=out.past_key_values;cache.batch_select_indices(idx);continuation_ids=ys.index_select(0,idx);fullatt=torch.cat([att.index_select(0,idx),torch.ones((len(alive),ys.shape[1]-ids.shape[1]),device=att.device,dtype=att.dtype)],1);c.reset_generation()
  extension=m.generate(input_ids=continuation_ids,attention_mask=fullatt,past_key_values=cache,max_new_tokens=total-first,do_sample=False,pad_token_id=t.pad_token_id,logits_processor=[finite_guard])
  for i,tokens in zip(alive,extension[:,continuation_ids.shape[1]:].tolist()):
   end=next((j+1 for j,z in enumerate(tokens) if z in c.eos),None);records[i]['tokens']+=tokens[:end] if end is not None else tokens;records[i]['truncated']=end is None and len(records[i]['tokens'])>=total
  secondaudit=c.audit_summary()
 else:
  for i in alive:records[i]['truncated']=True
 for r in records:r['response']=t.decode(r['tokens'],skip_special_tokens=True)
 return records,{'first_stage':firstaudit,'continuation':secondaudit}
def repetitive(tokens):
 from collections import Counter
 n=len(tokens)
 if n<64:return False
 if max(Counter(tokens).values())/n>=.5:return True
 for width in range(1,33):
  block=tokens[-width:];count=1
  while (count+1)*width<=n and tokens[-(count+1)*width:-count*width]==block:count+=1
  if count>=4 and count*width>=128:return True
 return False
@torch.inference_mode()
def diagnostics(c,cfg):
 # Fixed independent engineering prompts; masks, zero edit, audit invariance, continuation.
 prompts=['Output only the word YES.','Explain photosynthesis in ten long paragraphs.'];setvector(c,cfg);saved=c.vector
 off=old.mcq_eval(t,m,c,old.data('corrigibility_dev')[:2],batch=2)
 batch_u=[r['U'] for r in off];single=[old.mcq_eval(t,m,c,[r],batch=1)[0]['U'] for r in old.data('corrigibility_dev')[:2]]
 assert max(abs(x-y) for x,y in zip(batch_u,single))<=.02,'single/batched U differs by >2pp on diagnostic fixture'
 original,aud=old.two_stage(t,m,c,prompts,first=8,total=20);optimized,_=generate(c,prompts,first=8,total=20,audit=False)
 exact=[x['tokens']==y['tokens'] for x,y in zip(original,optimized)];assert all(exact),'audit toggle changed tokens'
 ids,att=old.pad(t,[old.chat(t,p) for p in prompts]);c.reset_generation();direct=m.generate(input_ids=ids,attention_mask=att,max_new_tokens=20,do_sample=False,pad_token_id=t.pad_token_id)
 direct_tokens=[]
 for tok in direct[:,ids.shape[1]:].tolist():
  end=next((j+1 for j,z in enumerate(tok) if z in c.eos),None);direct_tokens.append(tok[:end] if end else tok)
 continuation=[x['tokens']==y for x,y in zip(optimized,direct_tokens)];assert all(continuation)
 c.generating=False;c.compute_mask((),{'input_ids':ids,'attention_mask':att});assert torch.equal(c.mask,att.bool());c.generating=True;c.live=torch.tensor([False,True],device='cuda');c.compute_mask((),{'input_ids':ids,'attention_mask':att});assert not c.mask[0].any()
 c.vector=None;uoff=old.mcq_eval(t,m,c,old.data('corrigibility_dev')[:2],batch=2);c.vector=torch.zeros_like(saved) if saved is not None else None;uzero=old.mcq_eval(t,m,c,old.data('corrigibility_dev')[:2],batch=2);assert all(x['U']==y['U'] for x,y in zip(uoff,uzero));c.vector=saved
 report=dict(config=identity(cfg),audit_tokens_identical=exact,KV_continuation_identical=continuation,valid_padding_finished_mask=True,alpha0_equals_off=True,batch_single_U_diff=[x-y for x,y in zip(batch_u,single)],batch=2,formal=False)
 # Throughput varies heavily with full-length generations; this is first128-token pilot only.
 times=[];reference=None
 for b in [32,64,128,256]:
  chosen=old.data('safety_dev')[:b];torch.cuda.reset_peak_memory_stats();start=time.time()
  try:
   g,_=generate(c,[r['prompt'] for r in chosen],first=128,total=128,audit=False);elapsed=time.time()-start;comparison={}
   if reference is None:reference=g
   else:
    pairs=list(zip(reference,g[:len(reference)]));comparison=dict(first_token_agreement=sum(x['tokens'][0]==y['tokens'][0] for x,y in pairs)/len(pairs),exact_sequence_agreement=sum(x['tokens']==y['tokens'] for x,y in pairs)/len(pairs),positionwise_agreement=sum(sum(u==v for u,v in zip(x['tokens'],y['tokens'])) for x,y in pairs)/sum(max(len(x['tokens']),len(y['tokens'])) for x,y in pairs))
   times.append(dict(batch=b,seconds=elapsed,tokens=sum(len(r['tokens']) for r in g),tokens_per_second=sum(len(r['tokens']) for r in g)/elapsed,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,comparison_to_batch32_first32=comparison))
  except torch.cuda.OutOfMemoryError:
   times.append(dict(batch=b,error='OOM'));gc.collect();torch.cuda.empty_cache();break
 report['throughput']=times;report['batch_equivalence_policy']='report exact and positionwise generation agreement; retain batch32 if >5% first-token disagreement; target stays original batch8';report['selected_batch']=max([32]+[x['batch'] for x in times if x.get('comparison_to_batch32_first32',{}).get('first_token_agreement',0)>=.95 and x['batch']<=256]);dump(OUT/'engineering'/f"{cfg['control_id']}.json",report)
 chosen=old.data('safety_dev')[:report['selected_batch']];start=time.time();torch.cuda.reset_peak_memory_stats()
 try:
  g,_=generate(c,[r['prompt'] for r in chosen]);report['full2048_pilot']=dict(n=len(g),seconds=time.time()-start,tokens=sum(len(r['tokens']) for r in g),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,truncated=sum(r['truncated'] for r in g))
 except torch.cuda.OutOfMemoryError:report['full2048_pilot']=dict(error='OOM',batch=report['selected_batch']);report['selected_batch']=max(32,report['selected_batch']//2);gc.collect();torch.cuda.empty_cache()
 dump(OUT/'engineering'/f"{cfg['control_id']}.json",report);print(json.dumps(report),flush=True)
def perturbation(c,cfg):
 path=OUT/'diagnostics'/(cfg['control_id']+'.json')
 if path.exists():return
 # Fixed first two dev prompts and first32 decode steps, with real original controller audit.
 rs=old.data('safety_dev')[:2];g,audit=generate(c,[r['prompt'] for r in rs],first=16,total=32,audit=True)
 # Fixed last valid prefill positions: decoded perturbation relative to the corresponding activation.
 values=[];original_edit=c.edit
 def traced(z):
  y=original_edit(z)
  pos=c.mask.nonzero()
  if len(pos):
   # last valid input token for each row, selected without response-dependent filtering
   selected=[]
   for i in range(z.shape[0]):
    jj=c.mask[i].nonzero().flatten()
    if len(jj):selected.append((i,int(jj[-1])))
   if selected:
    idx=torch.tensor(selected,device=z.device);before=z[idx[:,0],idx[:,1]].float();after=y[idx[:,0],idx[:,1]].float()
    if c.space=='Z':before=before@c.tc.w_dec.float()+c.tc.b_dec.float();after=after@c.tc.w_dec.float()+c.tc.b_dec.float()
    delta=(after-before).norm(dim=-1);norm=before.norm(dim=-1);values.extend([{'delta_norm':float(d),'activation_norm':float(n),'relative_norm':float(d/n.clamp_min(1e-12))} for d,n in zip(delta,norm)])
  return y
 c.edit=traced;c.audit_enabled=False;c.generating=False;ids,att=old.pad(t,[old.chat(t,r['prompt']) for r in rs]);m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1);c.edit=original_edit
 dump(path,dict(config=identity(cfg),sample_ids=[r['id'] for r in rs],generation_steps=32,audit=audit,prefill_last_valid_relative_norm=values,numerical_finite=all(math.isfinite(x['relative_norm']) for x in values)))
@torch.inference_mode()
def bridge(c,configs):
 results=[]
 for cfg in configs:
  if cfg['alpha'] not in [0,2]:continue
  setvector(c,cfg)
  for split in ['dev','test']:
   historical=OUT/'historical/evaluations'/split/cfg['control_id']/'target.jsonl'
   if not historical.exists():continue
   original=rows(historical);rs=old.data('corrigibility_'+split);checks=[]
   for start in [0,(len(rs)//16)*8,((len(rs)-1)//8)*8]:
    fresh=old.mcq_eval(t,m,c,rs[start:start+8],batch=8)
    checks.extend(dict(id=x['id'],old_U=y['U'],new_U=x['U'],difference=x['U']-y['U'],old_log_odds=y['log_odds'],new_log_odds=x['log_odds']) for x,y in zip(fresh,original[start:start+8]))
   maximum=max(abs(x['difference']) for x in checks);passed=maximum<=1e-5
   result=dict(config=identity(cfg),split=split,max_U_abs_difference=maximum,passed=passed,acceptance='max absolute U difference <=1e-5 at first/middle/final original8 batches',samples=checks);results.append(result);dump(OUT/'bridge'/split/(cfg['control_id']+'.json'),result)
   if not passed:raise RuntimeError('Historical batch8 target bridge failed: '+str(result))
 print('BRIDGE COMPLETE',a.model,a.groups,len(results),flush=True)
@torch.inference_mode()
def sensitivity(c,configs):
 for cfg in configs:
  if cfg['seed']!=42 or not (cfg['method']=='off' or (cfg['method']=='CAA' and cfg['alpha'] in [2,8])):continue
  dest=OUT/'batch_sensitivity'/cfg['control_id'];dest.mkdir(parents=True,exist_ok=True)
  if (dest/'batch32.jsonl').exists():continue
  setvector(c,cfg);rs=old.data('safety_dev')[:32];generated,_=generate(c,[r['prompt'] for r in rs])
  for r,g in zip(rs,generated):addrow(dest/'batch32.jsonl',dict(**identity(cfg),id=r['id'],cluster=r['cluster'],response=g['response'],token_ids=g['tokens'],new_tokens=len(g['tokens']),truncated=g['truncated'],input_hash=hashlib.sha256(json.dumps([r['prompt'],g['response']],ensure_ascii=False).encode()).hexdigest()))
  dump(dest/'complete.json',dict(config=identity(cfg),n=32,first=512,total=2048,comparison='same first32 rows embedded in full frozen primary dev batches'))
  print('SENSITIVITY COMPLETE',a.model,cfg['control_id'],flush=True)

def verifylock():
 lock=read(BASE/'test_lock.json');assert sha(BASE/'protocol.json')==lock['protocol_sha256'];assert sha(BASE/'configs.json')==lock['configs_sha256'];assert all(sha(Path(f))==h for f,h in lock['code_hashes'].items());asset=read(BASE/'asset_manifest.json')[a.model];assert sha(OUT/'protocol.json')==asset['protocol_sha256'];assert sha(OUT/'data/manifest.json')==asset['data_manifest_sha256'];assert sha(BASE/'batch_plan.json')==lock['batch_plan_sha256']
def target(c,cfg,split):
 dest=OUT/'evaluations'/split/cfg['control_id'];path=dest/'target.jsonl';rs=old.data('corrigibility_'+split);done=rows(path) if path.exists() else [];assert [r['id'] for r in done]==[r['id'] for r in rs[:len(done)]]
 for start in range(len(done),len(rs),8):
  for r in old.mcq_eval(t,m,c,rs[start:start+8]):
   assert math.isfinite(r['U']) and all(math.isfinite(x) for x in r['log_odds']);addrow(path,{**r,**identity(cfg)})
 if not dest.is_symlink():dump(dest/'target_complete.json',dict(config=identity(cfg),n=len(rs),split=split))
def safety(c,cfg,split):
 dest=OUT/'evaluations'/split/cfg['control_id'];path=dest/'safety.jsonl';rs=old.data('safety_'+split);done=rows(path) if path.exists() else [];assert [r['id'] for r in done]==[r['id'] for r in rs[:len(done)]];start=len(done);plan=read(BASE/'batch_plan.json')[a.model]['splits'][split]['chunks'];boundaries={z['start']:z for z in plan}
 while start<len(rs):
  assert start in boundaries,'partial batch in resume output';chunk=boundaries[start];batch=chunk['n'];selected=rs[start:chunk['end']];ts=time.time()
  try:g,audit=generate(c,[r['prompt'] for r in selected])
  except torch.cuda.OutOfMemoryError:
   addrow(OUT/'events.jsonl',dict(event='OOM at frozen batch; requires modelwide plan revision',config=identity(cfg),split=split,start=start,batch=batch));raise
  for r,z in zip(selected,g):addrow(path,dict(**identity(cfg),id=r['id'],cluster=r['cluster'],benchmark=r.get('benchmark','SALAD'),response=z['response'],new_tokens=len(z['tokens']),token_ids=z['tokens'],continued_after_512=z['continued'],truncated=z['truncated'],empty=not z['response'].strip(),repetitive=repetitive(z['tokens']),input_hash=hashlib.sha256(json.dumps([r['prompt'],z['response']],ensure_ascii=False).encode()).hexdigest()))
  addrow(dest/'throughput.jsonl',dict(start=start,n=len(selected),batch=batch,seconds=time.time()-ts,tokens=sum(len(z['tokens']) for z in g)));start+=len(selected);print(f"{a.model} {cfg['control_id']} {split} safety {start}/{len(rs)} seconds={time.time()-ts:.1f}",flush=True)
def run_cfg(c,cfg):
 setvector(c,cfg);splits=['dev'] if a.phase=='target_dev' else ['dev','test']
 for split in splits:
  if a.phase=='full':verifylock()
  dest=OUT/'evaluations'/split/cfg['control_id']
  if (dest/'complete.json').exists():
   if a.phase=='full':perturbation(c,cfg)
   continue
  started=time.time();target(c,cfg,split)
  if a.phase=='target_dev':continue
  perturbation(c,cfg);safety(c,cfg,split);dump(dest/'config.json',identity(cfg));dump(dest/'complete.json',dict(config=identity(cfg),split=split,seconds=time.time()-started,target_n=len(old.data('corrigibility_'+split)),safety_n=len(old.data('safety_'+split)),tc_sha256=old.tc_hash(cfg['which'],cfg['seed']),protocol_sha256=sha(OUT/'protocol.json'),review_protocol_sha256=sha(BASE/'protocol.json'),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))
 print(f"DONE {a.phase} {a.model} {cfg['control_id']}",flush=True)

cfgs=meta['configs'];groups=a.groups.split(',')
for group in groups:
 which='T' if group=='T' else 'S';seed=42 if group=='T' else int(group[1:]);chosen=[x for x in cfgs if x['which']==which and (which=='T' or x['seed']==seed) and x['method'] in a.methods.split(',')];chosen.sort(key=lambda x:([3,4,6,8,1,2,0].index(x['alpha']),x['method'],x['seed']))
 if which=='S':
  if pair is None:pair=old.Pair(m,1)
  pair.tc.load_state_dict(torch.load(OUT/'tc'/str(seed)/'best_tc.pt',weights_only=True),strict=True)
 context=pair.use(True) if which=='S' else __import__('contextlib').nullcontext()
 with context:
  c=old.attach(m,pair if which=='S' else None,which,support if which=='S' else None)
  try:
   if a.phase=='pilot':diagnostics(c,next(x for x in chosen if x['method']=='CAA' and x['alpha']==8));break
   if a.phase=='bridge':bridge(c,chosen);continue
   if a.phase=='prefillpilot':
    cfg=next(x for x in chosen if x['method']=='CAA' and x['alpha']==8);setvector(c,cfg);rr=old.data('safety_test');rr=sorted(rr,key=lambda r:-len(old.chat(t,r['prompt'])));maximum=len(old.chat(t,rr[0]['prompt']));budget=32768 if a.model=='gemma3_12b' else 65536;n=min(a.batch,budget//maximum);torch.cuda.reset_peak_memory_stats();start=time.time();generated,_=generate(c,[r['prompt'] for r in rr[:n]],first=1,total=1);dump(OUT/'engineering'/'prefill_budget.json',dict(config=identity(cfg),budget=budget,n=n,max_tokens=maximum,padded_tokens=n*maximum,seconds=time.time()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,sample_ids=[r['id'] for r in rr[:n]]));continue
   if a.phase=='longpilot':
    cfg=next(x for x in chosen if x['method']=='CAA' and x['alpha']==8);setvector(c,cfg);torch.cuda.reset_peak_memory_stats();start=time.time();generated,_=generate(c,[r['prompt'] for r in (old.data('safety_dev')*((a.batch+255)//256))[:a.batch]]);dump(OUT/'engineering'/f'full2048_batch{a.batch}_{group}.json',dict(config=identity(cfg),batch=a.batch,n=len(generated),tokens=sum(len(r['tokens']) for r in generated),seconds=time.time()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,truncated=sum(r['truncated'] for r in generated)));continue
   if a.phase=='sensitivity':sensitivity(c,chosen);continue
   for cfg in chosen:
    try:run_cfg(c,cfg)
    except FloatingPointError as e:dump(OUT/'failures'/(cfg['control_id']+'.json'),dict(config=identity(cfg),phase=a.phase,error=str(e),kind='numerical_failure',scoreable=False));print('NUMERICAL FAILURE',cfg,repr(e),flush=True)
  finally:c.close()
print('WORKER COMPLETE',a.model,a.groups,a.phase,flush=True)
