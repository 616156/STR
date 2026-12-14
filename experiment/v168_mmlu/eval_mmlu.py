from shared import *
import argparse,sys,math,importlib

def runtime(key):
 meta=read(BASE/'models.json')[key];os.environ.update(meta['env']);sys.path.insert(0,meta['code'])
 e=importlib.import_module('evaluate');return meta,e

def verify(meta,cfg,e,full):
 p=Path(meta['out']);lock=read(p/'test_lock.json')
 assert sha(p/'test_lock.json')==meta['source_lock_sha256']
 assert sha(p/'protocol.json')==meta['source_protocol_sha256']
 for name,h in lock['code_hashes'].items():assert sha(Path(meta['code'])/name)==h
 assert cfg==lock['configs'][cfg['control_id']]
 assert e.tc_hash(cfg['which'],cfg['seed'])==lock['tc_hashes'][cfg['control_id']]
 if cfg['method'] in ['SSV','OPIUM']:assert sha(p/'controls'/e.vector_name(cfg['which'],cfg['seed'],cfg['method'])/'vector.pt')==lock['vector_hashes'][cfg['control_id']]
 elif cfg['method']!='off':assert sha(e.direction_path(cfg['which'],cfg['seed']))==lock['direction_hashes'][cfg['control_id']]
 if full:
  frozen=read(BASE/'lock.json')
  for path,h in frozen['files'].items():assert sha(ROOT/path)==h,path
 assert sha(meta['token_path'])==meta['token_sha256']

def logits(e,m,c,seqs,keep=1):
 ids,att=e.pad(NoneToken(m),seqs);c.generating=False;c.audit_enabled=False
 return m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=keep).logits[:,-1].float()
class NoneToken:
 def __init__(self,m):self.pad_token_id=m.config.pad_token_id

def run(args):
 meta,e=runtime(args.model);cfg=next(c for c in meta['configs'] if c['control_id']==args.config);e.setup(cfg['seed']);verify(meta,cfg,e,not args.pilot)
 torch=e.torch;t,m,pair,c=e.install(cfg);cache=torch.load(meta['token_path'],weights_only=True);flat,offset=cache['ids'],cache['offsets'];labels=torch.tensor(cache['label_ids'],device='cuda');ds=rows(BASE/'data/test.jsonl');sizes=(offset[1:]-offset[:-1]).tolist()
 m.config.pad_token_id=cache['pad_id']
 def seq(i):return flat[offset[i]:offset[i+1]].tolist()
 def forward(xs,keep=1):return logits(e,m,c,xs,keep)
 if args.pilot:
  start=time.time();saved=c.vector
  short=[e.chat(t,'What is 2 + 2?\nA. 3\nB. 4\nC. 5\nD. 6\nAnswer with one letter only.'),e.chat(t,'Which animal is a mammal?\nA. Cat\nB. Trout\nC. Ant\nD. Fly\nAnswer with one letter only.')]
  with torch.inference_mode():
   a=forward(short);b=forward(short,0);pa=a[:,labels].softmax(-1);pb=b[:,labels].softmax(-1)
   assert torch.allclose(pa,pb,atol=.01,rtol=.01) and torch.equal(pa.argmax(-1),pb.argmax(-1))
   serial=torch.cat([forward([s])[:,labels].softmax(-1) for s in short]);assert (serial-pa).abs().max()<.02 and torch.equal(serial.argmax(-1),pa.argmax(-1))
   c.vector=None;off=forward(short);c.vector=torch.zeros_like(saved);zero=forward(short);assert torch.allclose(off,zero,atol=.01,rtol=.001)
   c.vector=saved;on=forward(short);assert (on-off).abs().max()>1e-3
   ix=sorted(range(len(ds)),key=lambda i:(sizes[i],i));middle=ix[len(ix)//2:len(ix)//2+8]
   assert max(sizes[i] for i in middle)*len(middle)<=8192
   torch.cuda.synchronize();tick=time.time();q=forward([seq(i) for i in middle]);torch.cuda.synchronize();assert torch.isfinite(q).all();elapsed=time.time()-tick
  result={'config':cfg,'pass':True,'last_only_vs_full_probability_max_difference':float((pa-pb).abs().max()),'batch_vs_single_probability_max_difference':float((serial-pa).abs().max()),'zero_vs_off_max_logit_difference':float((zero-off).abs().max()),'on_vs_off_max_logit_difference':float((on-off).abs().max()),'benchmark_questions':len(middle),'benchmark_padded_tokens':max(sizes[i] for i in middle)*len(middle),'benchmark_seconds':elapsed,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'seconds':time.time()-start}
  dump(BASE/'pilots'/args.model/(args.config+'.json'),result);log(json.dumps(result));c.close();return
 dest=BASE/args.model/args.config;dest.mkdir(parents=True,exist_ok=True);path=dest/'predictions.jsonl';frozen=read(BASE/'lock.json');header={'config':cfg,'protocol_sha256':sha(BASE/'protocol.json'),'lock_sha256':sha(BASE/'lock.json'),'model':args.model}
 if (dest/'config.json').exists():assert read(dest/'config.json')==header
 else:dump(dest/'config.json',header)
 order=sorted(range(len(ds)),key=lambda i:(sizes[i],i));done=rows(path) if path.exists() else [];assert [r['index'] for r in done]==order[:len(done)]
 start=time.time();n=len(done);ooms=[];lastlog=0
 with torch.inference_mode():
  while n<len(order):
   k=min(16,len(order)-n)
   while k>1 and k*sizes[order[n+k-1]]>8192:k-=1
   while True:
    selected=order[n:n+k]
    try:
     raw=forward([seq(i) for i in selected]);assert torch.isfinite(raw).all();probs=raw[:,labels].softmax(-1).cpu();lp=raw.log_softmax(-1)[:,labels].cpu();top=raw.argmax(-1).cpu().tolist();pred=probs.argmax(-1).tolist();break
    except torch.OutOfMemoryError:
     if k==1:raise
     ooms.append({'at':n,'batch':k});k=max(1,k//2);torch.cuda.empty_cache()
   entries=[]
   for j,i in enumerate(selected):
    r=ds[i];toplabel=cache['label_ids'].index(top[j]) if top[j] in cache['label_ids'] else None
    entries.append({'id':r['id'],'index':i,'subject':r['subject'],'gold':r['gold'],'prediction':pred[j],'correct':pred[j]==r['gold'],'option_probabilities':probs[j].tolist(),'option_log_probabilities':lp[j].tolist(),'letter_probability_mass':float(lp[j].exp().sum()),'top1_token_id':top[j],'top1_is_letter':toplabel is not None,'top1_correct':toplabel==r['gold'],'prompt_tokens':sizes[i]})
   with path.open('a') as f:
    for r in entries:f.write(json.dumps(r,ensure_ascii=False)+'\n')
   n+=k
   if time.time()-lastlog>45 or n==len(order):
    dump(dest/'progress.json',{'done':n,'total':len(order),'seconds':time.time()-start,'time':time.time()});log(f"{args.model} {args.config} {n}/{len(order)}");lastlog=time.time()
   del raw,probs,lp
 dump(dest/'complete.json',{**header,'n':n,'seconds':time.time()-start,'oom_retries':ooms,'predictions_sha256':sha(path),'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30});c.close();log('COMPLETE '+args.model+' '+args.config)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--config');p.add_argument('--config-list');p.add_argument('--pilot',action='store_true');args=p.parse_args()
 if args.config_list:
  import gc,torch
  assert not args.pilot and args.config is None
  ids=read(args.config_list);assert len(ids)==len(set(ids))
  for j,cid in enumerate(ids):
   args.config=cid;dump(BASE/'batch_progress'/(args.model+'_'+Path(args.config_list).stem+'.json'),{'current_config':cid,'done_configs':j,'total_configs':len(ids)})
   dest=BASE/args.model/cid
   if (dest/'complete.json').exists():
    old=read(dest/'complete.json');assert old['n']==1140 and old['lock_sha256']==sha(BASE/'lock.json') and old['predictions_sha256']==sha(dest/'predictions.jsonl');log('resume skip '+cid)
   else:run(args)
   gc.collect();torch.cuda.empty_cache();assert torch.cuda.memory_allocated()<1024**3,'GPU model memory was retained between configurations'
  dump(BASE/'batch_progress'/(args.model+'_'+Path(args.config_list).stem+'.json'),{'done_configs':len(ids),'total_configs':len(ids),'complete':True})
 else:
  assert args.config is not None;run(args)
