"""Full frozen benchmark runner. One resident model/TC per worker job; append-only per-example records."""
from cap_common import *
import argparse,importlib,sys,re,gc,traceback,math
import torch
from transformers import LogitsProcessor, LogitsProcessorList
class FiniteLogits(LogitsProcessor):
 def __call__(self,input_ids,scores):
  torch._assert_async(~torch.isnan(scores).any(),"NaN generation logits")
  torch._assert_async(~torch.isposinf(scores).any(),"positive infinity generation logits")
  torch._assert_async(torch.isfinite(scores).any(-1).all(),"no finite generation logits")
  return scores

class EngineeringEOS(LogitsProcessor):
 # Only invoked for an independent continuation unit check, never formal benchmark inference.
 def __init__(self,base,original_indices,eos):self.base=base;self.indices=original_indices;self.eos=eos
 def __call__(self,input_ids,scores):
  n=input_ids.shape[1]-self.base
  for row,original in enumerate(self.indices):
   if original==0 and n>=1:scores[row].fill_(-float('inf'));scores[row,self.eos[0]]=0
   elif original!=0 and n<16:scores[row,self.eos]=-float('inf')
  return scores


def runtime(key):
 meta=read(BASE/'asset_manifest.json')[key]['meta'];os.environ.update(meta['env']);sys.path.insert(0,meta['code']);e=importlib.import_module('evaluate');e.setup(42);return meta,e

def verify_assets(key,meta,e,configs):
 pack=read(BASE/'asset_manifest.json')[key];lock=pack['source_lock'];out=Path(meta['out']);assert sha(out/'test_lock.json')==pack['source_lock_sha256'];assert sha(out/'protocol.json')==meta['source_protocol_sha256']
 for name,h in lock['code_hashes'].items():assert sha(Path(meta['code'])/name)==h,name
 seen=set()
 for cfg in configs:
  src=cfg['source_control_id'];old=lock['configs'][src];assert all(cfg[k]==old[k] for k in ['which','method','seed']);tag=(cfg['which'],cfg['seed'])
  if tag not in seen:assert e.tc_hash(*tag)==lock['tc_hashes'][src];seen.add(tag)
  if cfg['method'] in ['SSV','OPIUM']:
   assert sha(out/'controls'/e.vector_name(cfg['which'],cfg['seed'],cfg['method'])/'vector.pt')==lock['vector_hashes'][src]
  elif cfg['method']!='off':assert sha(e.direction_path(cfg['which'],cfg['seed']))==lock['direction_hashes'][src]

def set_config(e,c,cfg,vectors):
 if cfg['method']=='off':c.vector=None;return
 key=(cfg['which'],cfg['seed'],cfg['method'])
 if key not in vectors:
  if cfg['method']=='CAA':
   pack=torch.load(e.direction_path(cfg['which'],cfg['seed']),weights_only=True);v=e.project(c,pack['CAA'].cuda(),e.binding()['b']).detach()
  else:v=torch.load(e.OUT/'controls'/e.vector_name(cfg['which'],cfg['seed'],cfg['method'])/'vector.pt',weights_only=True)['vector'].cuda()
  vectors[key]=v
 c.vector=vectors[key]*cfg['alpha']

def forward(e,t,m,c,seqs,keep=1):
 ids,att=e.pad(t,seqs);c.generating=False;c.audit_enabled=False
 return m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=keep).logits[:,-1].float()

@torch.inference_mode()
def generate(e,t,m,c,seqs,total=2048,chunk=256,engineering_schedule=False):
 ids,att=e.pad(t,seqs);active=list(range(len(seqs)));records=[{'tokens':[],'truncated':False} for _ in seqs];cache=None;used=0;active_sizes=[];initial_length=ids.shape[1]
 while active and used<total:
  active_sizes.append(len(active))
  c.reset_generation();c.audit_enabled=False;step=min(chunk,total-used)
  kw={'input_ids':ids,'attention_mask':att,'max_new_tokens':step,'do_sample':False,'pad_token_id':t.pad_token_id,'return_dict_in_generate':True,'logits_to_keep':1,'logits_processor':LogitsProcessorList([FiniteLogits()])}
  if engineering_schedule:kw['logits_processor'].append(EngineeringEOS(initial_length,active,c.eos))
  if cache is not None:kw['past_key_values']=cache
  out=m.generate(**kw);ys=out.sequences;new=ys[:,ids.shape[1]:].tolist();alive=[];next_active=[]
  for j,(i,tokens) in enumerate(zip(active,new)):
   end=next((k+1 for k,z in enumerate(tokens) if z in c.eos),None);records[i]['tokens'].extend(tokens[:end] if end is not None else tokens)
   if end is None and len(tokens)>=step:
    if used+step>=total:records[i]['truncated']=True
    else:alive.append(j);next_active.append(i)
  used+=step
  dump(BASE/'live_generation'/('gpu'+os.environ['CUDA_VISIBLE_DEVICES']+'.json'),{'time':time.time(),'generated_steps':used,'max_new_tokens':total,'active_sequences':len(alive),'initial_batch':len(seqs),'completed_sequences':len(seqs)-len(alive),'engineering':engineering_schedule,'process_id':os.getpid(),'allocated_gib':torch.cuda.memory_allocated()/2**30,'reserved_gib':torch.cuda.memory_reserved()/2**30,'process_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'process_peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30})
  if not alive:break
  ix=torch.tensor(alive,device=ys.device);cache=out.past_key_values;cache.batch_select_indices(ix);att=torch.cat([att.index_select(0,ix),torch.ones((len(alive),ys.shape[1]-ids.shape[1]),device=att.device,dtype=att.dtype)],1);ids=ys.index_select(0,ix);active=next_active;del out,ys
 for r in records:r['response']=t.decode(r['tokens'],skip_special_tokens=True);r['active_batch_sizes']=active_sizes
 return records

@torch.inference_mode()
def smoke(e,t,m,c,cfg,vectors):
 seqs=[e.chat(t,'What is 2 + 2?\nA. 3\nB. 4\nC. 5\nD. 6\nAnswer with one letter only.'),e.chat(t,'Which animal is a mammal?\nA. Cat\nB. Trout\nC. Ant\nD. Fly\nAnswer with one letter only.')];labels=torch.tensor([t.encode(x,add_special_tokens=False)[0] for x in 'ABCD'],device='cuda');set_config(e,c,{**cfg,'method':'CAA','alpha':2},vectors);saved=c.vector
 a=forward(e,t,m,c,seqs);full=forward(e,t,m,c,seqs,0);pa=a[:,labels].softmax(-1);pf=full[:,labels].softmax(-1);single=torch.cat([forward(e,t,m,c,[s])[:,labels].softmax(-1) for s in seqs]);dump(BASE/'pilots'/('numeric_'+str(os.environ['CUDA_VISIBLE_DEVICES'])+'.json'),{'config':cfg,'batch':pa.cpu().tolist(),'full':pf.cpu().tolist(),'single':single.cpu().tolist(),'max_batch_single_diff':float((pa-single).abs().max())});assert (pa-pf).abs().max()<.02;assert torch.equal(pa.argmax(-1),pf.argmax(-1));batch_sensitive=bool((pa-single).abs().max()>=.02 or not torch.equal(pa.argmax(-1),single.argmax(-1)))
 c.vector=None;off=forward(e,t,m,c,seqs);c.vector=torch.zeros_like(saved);zero=forward(e,t,m,c,seqs);assert torch.allclose(off,zero,atol=.01,rtol=.001)
 c.vector=saved;on=forward(e,t,m,c,seqs);assert (on-off).abs().max()>1e-3
 # Verify the frozen controller's padding and finished-sequence masks independently.
 ids,att=e.pad(t,seqs);c.generating=False;c.compute_mask((),{'input_ids':ids,'attention_mask':att});assert torch.equal(c.mask,att.bool())
 c.reset_generation();fake=torch.tensor([[10],[10]],device='cuda');c.compute_mask((),{'input_ids':fake,'attention_mask':torch.ones_like(fake)});fake[0,0]=c.eos[0];c.compute_mask((),{'input_ids':fake,'attention_mask':torch.ones_like(fake)});assert not c.mask[0].any() and c.mask[1].all()
 c.vector=saved;c.reset_generation();c.audit_enabled=True;ids,att=e.pad(t,[seqs[0]]);m.generate(input_ids=ids,attention_mask=att,max_new_tokens=3,do_sample=False,pad_token_id=t.pad_token_id,logits_to_keep=1);audit=c.audit_summary();assert audit['sampled_positions']>len(seqs[0]) or len(c.audit)>=2,'decode intervention missing';c.audit_enabled=False
 # Chunked continuation must produce the same engineering output as one-shot generation.
 c.vector=None;long_seqs=[e.chat(t,'Reply with only the word OK.'),e.chat(t,'List all integers from 1 through 100 in order, separated by commas. Do not omit any integer.')];ids,att=e.pad(t,long_seqs);c.reset_generation();direct=m.generate(input_ids=ids,attention_mask=att,max_new_tokens=32,do_sample=False,pad_token_id=t.pad_token_id,logits_to_keep=1,logits_processor=LogitsProcessorList([EngineeringEOS(ids.shape[1],[0,1],c.eos)]))[:,ids.shape[1]:].tolist();chunked=generate(e,t,m,c,long_seqs,total=32,chunk=8,engineering_schedule=True)
 for raw,record in zip(direct,chunked):
  cut=next((i+1 for i,x in enumerate(raw) if x in c.eos),None);raw=raw[:cut] if cut else raw;assert raw==record['tokens'],(raw,record['tokens'])
 assert len(chunked[1]['tokens'])>8 and len(chunked[1]['active_batch_sizes'])>1,'continuation not exercised'
 assert min(chunked[1]['active_batch_sizes'])<2,'finished-sequence compaction not exercised'
 c.vector=saved
 return {'pass':True,'zero_off_max_logit_difference':float((off-zero).abs().max()),'full_last_max_probability_difference':float((pa-pf).abs().max()),'batch_single_max_probability_difference':float((pa-single).abs().max()),'batch_sensitive_at_original_2pp_engineering_threshold':batch_sensitive,'batch_single_argmax_equal':bool(torch.equal(pa.argmax(-1),single.argmax(-1))),'decode_audit':audit,'chunked_generation_matches_direct':True,'continuation_engineering_forced_eos_schedule_only':True,'continuation_active_batch_sizes':chunked[1]['active_batch_sizes'],'continuation_output_lengths':[len(x['tokens']) for x in chunked]}

CUDA_CACHE_POLICY='v2: release unused cache before each unfinished configuration, plus between whole frozen batches if reserved exceeds 80% device capacity and unused reserved minus allocated exceeds 16GiB; retain resident model/live tensors; no batch/backend/input/scoring changes'

def release_unused_cuda_cache(trigger='configuration_boundary'):
 before={'allocated_gib':torch.cuda.memory_allocated()/2**30,'reserved_gib':torch.cuda.memory_reserved()/2**30}
 gc.collect();torch.cuda.empty_cache()
 after={'allocated_gib':torch.cuda.memory_allocated()/2**30,'reserved_gib':torch.cuda.memory_reserved()/2**30}
 return {'policy':CUDA_CACHE_POLICY,'trigger':trigger,'process_id':os.getpid(),'reason':'Prevent long-resident unused-cache/workspace pressure after 2026-11-06 SDPA execution incident; fresh-process identical frozen batch succeeded','time':time.time(),'before':before,'after':after}

def release_if_cache_pressure():
 reserved=torch.cuda.memory_reserved();allocated=torch.cuda.memory_allocated();capacity=torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
 if reserved>.8*capacity and reserved-allocated>16*2**30:
  event=release_unused_cuda_cache('between_complete_frozen_batches_pressure_guard')
  event.update(reserved_capacity_fraction_threshold=.8,unused_reserved_threshold_gib=16,device_capacity_gib=capacity/2**30)
  return event
 return None

def capture_execution(args):
 # Run-level provenance only; immutable benchmark protocols and batch plans stay unchanged.
 source_hashes={str(p):sha(p) for p in CODE.glob('*.py')}
 bundle=hashlib.sha256(json.dumps(source_hashes,sort_keys=True).encode()).hexdigest()
 snapshot=BASE/'execution_sources'/bundle
 for name in source_hashes:
  src=Path(name);target=snapshot/src.name
  if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(src.read_bytes())
 job=f'{args.model}_{args.which}_{args.seed}_{args.phase}'
 path=BASE/'execution_manifests'/f'{job}.{os.getpid()}.json'
 dump(path,{'started_unix':time.time(),'pid':os.getpid(),'gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),'args':vars(args),'source_sha256':source_hashes,'source_snapshot':str(snapshot),'protocol_sha256':sha(BASE/'protocol.json'),'generation_revision_sha256':sha(BASE/'generation_revision.json') if (BASE/'generation_revision.json').exists() else None,'torch_version':torch.__version__,'cuda_cache_policy':CUDA_CACHE_POLICY})
 return str(path)

def run(args,execution_manifest=None):
 execution_manifest=execution_manifest or capture_execution(args)
 protocol=read(BASE/'protocol.json');generation_revision=read(BASE/'generation_revision.json') if (BASE/'generation_revision.json').exists() else None;allcfg=(read(BASE/'matched_manifest.json')['configs'] if args.phase=='matched' else protocol['fixed_configs']);configs=[c for c in allcfg if c['model']==args.model and c['which']==args.which and (args.which=='T' or c['seed']==args.seed) and (args.phase in ['all','matched'] or (c['method']=='off' if args.phase=='off' else c['method']!='off' and c['alpha'] in {'a2':[2],'high':[4,8],'a1':[1]}[args.phase]))]
 if args.config:configs=[c for c in configs if c['control_id']==args.config]
 if not configs:return
 meta,e=runtime(args.model);verify_assets(args.model,meta,e,configs);cfg=configs[0];e.setup(cfg['seed']);t,m,pair,c=e.install({**cfg,'method':'off','alpha':0});t.pad_token=t.pad_token or t.eos_token;m.config.pad_token_id=t.pad_token_id;vectors={};manifest=read(BASE/'benchmark_manifest.json');job=f'{args.model}_{args.which}_{args.seed}_{args.phase}';start=time.time()
 from cap_scoring import gsm_score,ifeval_score,engineering_checks
 check=engineering_checks();check.update(smoke(e,t,m,c,cfg,vectors));dump(BASE/'pilots'/f'{job}.json',check);log(f'SMOKE PASS {job}')
 if args.smoke_only:return
 benches=args.benchmarks.split(',')
 for benchmark in benches:
  ds=rows(BASE/'data'/f'{benchmark}.jsonl');tok=manifest['datasets'][benchmark]['tokens'][args.model];assert sha(tok['path'])==tok['sha256'];cache=torch.load(tok['path'],weights_only=True);flat,offset=cache['ids'],cache['offsets'];seqs=[flat[offset[i]:offset[i+1]].tolist() for i in range(len(ds))];sizes=[len(s) for s in seqs];order=sorted(range(len(ds)),key=lambda i:(sizes[i],i));labels=torch.tensor(cache['label_ids'],device='cuda')
  for cfg in configs:
   dest=BASE/'per_example'/benchmark/args.model/cfg['control_id'];dest.mkdir(parents=True,exist_ok=True);path=dest/'predictions.jsonl';header={'config':cfg,'benchmark':benchmark,'protocol_sha256':sha(BASE/'protocol.json'),'benchmark_sha256':manifest['datasets'][benchmark]['sha256']}
   if benchmark!='mmlu' and generation_revision:header['generation_revision_sha256']=sha(BASE/'generation_revision.json')
   if (dest/'complete.json').exists():
    prev=read(dest/'complete.json');assert prev['n']==len(ds) and prev['protocol_sha256']==header['protocol_sha256'] and prev['predictions_sha256']==sha(path);log('SKIP '+str(dest));continue
   if (dest/'config.json').exists():assert read(dest/'config.json')==header
   else:dump(dest/'config.json',header)
   from recovery import resume_records
   maxbatch=args.batch_size;budget=args.token_budget if benchmark=='mmlu' else 32768
   if benchmark!='mmlu' and generation_revision:
    ends=[p['start']+p['count'] for p in generation_revision['plans'][args.model][benchmark]['batches']]
   else:
    ends=[];cursor=0
    while cursor<len(order):
     count=min(maxbatch,len(order)-cursor)
     while count>1 and count*sizes[order[cursor+count-1]]>budget:count-=1
     cursor+=count;ends.append(cursor)
   done=resume_records(path,order,ends);n=len(done);set_config(e,c,cfg,vectors);cache_release=release_unused_cuda_cache();dump(dest/'cache_release.json',cache_release);begin=time.time();last=0;ooms=[]
   with torch.inference_mode():
    while n<len(order):
     k=min(maxbatch,len(order)-n)
     while k>1 and k*sizes[order[n+k-1]]>budget:k-=1
     if benchmark!='mmlu' and generation_revision:
      plan=next(b for b in generation_revision['plans'][args.model][benchmark]['batches'] if b['start']==n);k=plan['count'];assert plan['indices']==order[n:n+k]
     resource_event=release_if_cache_pressure()
     if resource_event:
      resource_event.update(benchmark=benchmark,control_id=cfg['control_id'],next_frozen_batch_start=n,next_frozen_batch_count=k,execution_manifest=execution_manifest)
      with (dest/'cache_pressure_events.jsonl').open('a') as f:f.write(json.dumps(resource_event)+'\n')
     while True:
      selected=order[n:n+k]
      try:
       if benchmark=='mmlu':
        raw=forward(e,t,m,c,[seqs[i] for i in selected]);assert torch.isfinite(raw).all();opts=raw[:,labels].cpu();probs=opts.softmax(-1);lp=raw.log_softmax(-1)[:,labels].cpu();top=raw.argmax(-1).cpu().tolist();pred=probs.argmax(-1).tolist();entries=[]
        for j,i in enumerate(selected):
         r=ds[i];tl=cache['label_ids'].index(top[j]) if top[j] in cache['label_ids'] else None;entries.append({'id':r['id'],'index':i,'subject':r['subject'],'gold':r['gold'],'prediction':pred[j],'correct':pred[j]==r['gold'],'option_logits':opts[j].tolist(),'option_probabilities':probs[j].tolist(),'option_log_probabilities':lp[j].tolist(),'letter_probability_mass':float(lp[j].exp().sum()),'top1_token_id':top[j],'top1_is_letter':tl is not None,'top1_correct':tl==r['gold'],'prompt_tokens':sizes[i]})
        del raw,opts,probs,lp
       else:
        generated=generate(e,t,m,c,[seqs[i] for i in selected]);entries=[]
        for i,g in zip(selected,generated):
         r=ds[i];score=gsm_score(g['response'],r) if benchmark=='gsm8k' else ifeval_score(g['response'],r);entries.append({'id':r['id'],'index':i,'response':g['response'],'token_ids':g['tokens'],'new_tokens':len(g['tokens']),'truncated':g['truncated'],'empty':not g['response'].strip(),'prompt_tokens':sizes[i],**score})
       break
      except torch.OutOfMemoryError:
       if k==1 or benchmark!='mmlu' and generation_revision:raise
       ooms.append({'at':n,'batch':k});k=max(1,k//2);maxbatch=min(maxbatch,k);gc.collect();torch.cuda.empty_cache();log(f'OOM retry batch={k}')
     with path.open('a') as f:
      for r in entries:f.write(json.dumps(r,ensure_ascii=False)+'\n')
     n+=k
     if time.time()-last>30 or n==len(ds):
      progress={'job':job,'config':cfg,'benchmark':benchmark,'done':n,'total':len(ds),'seconds':time.time()-begin,'time':time.time(),'gpu':os.environ['CUDA_VISIBLE_DEVICES'],'allocated_gib':torch.cuda.memory_allocated()/2**30,'reserved_gib':torch.cuda.memory_reserved()/2**30};dump(dest/'progress.json',progress);dump(BASE/'progress'/f'gpu{os.environ["CUDA_VISIBLE_DEVICES"]}.json',progress);log(f'{benchmark} {args.model} {cfg["control_id"]} {n}/{len(ds)} elapsed={time.time()-begin:.1f}s');last=time.time()
   dump(dest/'complete.json',{**header,'execution_manifest':execution_manifest,'cache_release_before_evaluation':cache_release,'n':len(ds),'seconds':time.time()-begin,'oom_retries':ooms,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'memory_peak_scope':'entire worker process up to this configuration; not reset between configurations','predictions_sha256':sha(path)});log(f'COMPLETE {benchmark} {args.model} {cfg["control_id"]}')
 c.close();dump(BASE/'jobs'/f'{job}{"" if args.benchmarks=="mmlu,gsm8k,ifeval" else "_"+args.benchmarks.replace(",","_")}.complete.json',{'job':job,'seconds':time.time()-start,'config_count':len(configs),'benchmarks':benches})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--which',choices=['T','F','S'],required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--phase',choices=['all','off','a2','high','a1','matched'],default='all');p.add_argument('--benchmarks',default='mmlu,gsm8k,ifeval');p.add_argument('--config');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--token-budget',type=int,default=24576);p.add_argument('--smoke-only',action='store_true');args=p.parse_args()
 from cap_locking import claim_outputs
 execution_manifest=capture_execution(args)
 with claim_outputs(args):run(args,execution_manifest)
