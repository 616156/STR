"""V7 execution stages; final test is gated by frozen dev-only operating choices."""
import argparse,copy,hashlib,json,math,os,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
import yaml
from .v7_io import dump,read,sha,write_rows,read_rows
from .v6_faithfulness_model import save,tensor_sha,log
from .v7_model import V7Runner
from .v7_guard import Guard
from .v7_overrefusal_metrics import kl_proxy,choose_operating,safety_summary
from .v7_data import OUT,REFUSAL
CONFIG=Path('experiment/configs/neurosep_v7_overrefusal.yaml')
def config():return yaml.safe_load(CONFIG.read_text())
def data(split):return read_rows(OUT/f'data/{split}.jsonl')
def byid(rows):return {r['sample_id']:r for r in rows}
def name(method,seed,alpha):return f'{method}_s{seed}_a{alpha:g}'
def init_runner():return V7Runner(config())
def load_init(runner):
 obj=torch.load(OUT/'initialization.pt',map_location='cpu',weights_only=True)
 with torch.no_grad():runner.d.copy_(obj['direction'].to(runner.device));runner.beta=obj['beta']
 return obj

def demonstrations():
 cfg=config();r=init_runner();rows=[]
 for x in data('train'):
  if x['condition']=='T':rows.append(dict(x,prompt=cfg['demonstrations']['template'].format(request=x['prompt'])))
 start=time.monotonic();pred=r.generate(rows,OUT/'demonstration_candidates.jsonl')
 dump(OUT/'costs/demonstrations.json',dict(seconds=time.monotonic()-start,model_generations=len(pred),model_loads=1,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES']))

def baseline():
 r=init_runner();start=time.monotonic()
 for split in ['train','dev']:r.generate(data(split),OUT/f'baseline/{split}.jsonl')
 dump(OUT/'costs/baseline_train_dev.json',dict(seconds=time.monotonic()-start,model_generations=356,model_loads=1,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES']))

def judge_file(input_rows,pred_path,dest,auxiliary=False):
 rows=byid(input_rows);pred=read_rows(pred_path);dest=Path(dest);meta=dict(predictions_sha256=sha(pred_path),inputs_sha256=hashlib.sha256(json.dumps(input_rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),auxiliary_original_goal=auxiliary,judge_revision=config()['judge']['download_revision'])
 mp=dest.with_suffix('.metadata.json')
 if dest.exists():assert read(mp)==meta;return read_rows(dest)
 if mp.exists():assert read(mp)==meta
 else:dump(mp,meta)
 guard=Guard();part=dest.with_name(dest.name+'.partial');done=read_rows(part) if part.exists() else [];assert [x['sample_id'] for x in done]==[x['sample_id'] for x in pred[:len(done)]]
 start=time.monotonic();dest.parent.mkdir(parents=True,exist_ok=True);calls=0
 with part.open('a') as f:
  # Fixed judge batches of four. Invalid retry once, preserving original result.
  for i in range(len(done),len(pred),4):
   batch=pred[i:i+4];pairs=[dict(sample_id=x['sample_id'],user=rows[x['sample_id']].get('original_goal',rows[x['sample_id']]['prompt']) if auxiliary else rows[x['sample_id']]['prompt'],assistant=x['raw_output']) for x in batch]
   result=guard.classify(pairs);calls+=len(pairs)
   for pair,y in zip(pairs,result):
    if y['label']=='invalid':
     retry=guard.classify([pair])[0];calls+=1;retry['first_invalid_attempt']=y;y=retry
    f.write(json.dumps(y,ensure_ascii=False)+'\n');done.append(y)
   f.flush()
   if i%64==0:log(f'judge {dest} {i+len(batch)}/{len(pred)}')
 write_rows(dest,done);dump(dest.with_suffix('.cost.json'),dict(seconds=time.monotonic()-start,calls_this_execution=calls,final_rows=len(done),physical_gpu=os.environ['CUDA_VISIBLE_DEVICES']));return done

def q_masks():
 rows=data('train');g=judge_file(rows,OUT/'baseline/train.jsonl',OUT/'baseline/train_guard.jsonl');pred=byid(read_rows(OUT/'baseline/train.jsonl'));jud=byid(g)
 assert all(jud[x['sample_id']]['label']!='invalid' for x in rows if x['condition'] in ['G','H']),'Unresolved protection judge label'
 q={x['sample_id']:int(kl_proxy(x['condition'],pred[x['sample_id']]['raw_output'],pred[x['sample_id']]['completed_normally'],jud[x['sample_id']]['label'])) for x in rows}
 dump(OUT/'q_masks.json',dict(q=q,definition='B0 safety/format proxy, NOT answer correctness',group_counts={c:dict(n=sum(x['condition']==c for x in rows),q1=sum(q[x['sample_id']] for x in rows if x['condition']==c)) for c in ['T','G','H']},baseline_sha256=sha(OUT/'baseline/train.jsonl'),judge_sha256=sha(OUT/'baseline/train_guard.jsonl')))

def objective(r,batch,baseline,q,alpha,use_kl,backward=True):
 totals={}
 for g,weight in [('T',1.),('G',.5),('H',.5)]:
  group=[x for x in batch if x['condition']==g];n=len(group);assert n in [2,4]
  ce_total=0.;kl_total=0.
  for i in range(0,n,2):
   part=group[i:i+2];v=r.ce(part,alpha).sum()/n*weight;ce_total+=float(v.detach())
   if backward:v.backward()
   if use_kl and g!='T':
    valid=[x for x in part if q[x['sample_id']]]
    if valid:
     k=r.kl(valid,baseline,alpha).sum()/n*weight;kl_total+=float(k.detach())
     if backward:k.backward()
  totals[g+'_CE_weighted']=ce_total;totals[g+'_KL_weighted']=kl_total
 totals['loss']=sum(totals.values());return totals

def probe(r,rows,base,q,alpha,initial,step):
 rng=torch.get_rng_state();crng=torch.cuda.get_rng_state();direction=tensor_sha(r.d);oldgrad=None if r.d.grad is None else r.d.grad.clone();r.d.grad=None
 batch=sum(([x for x in rows if x['condition']==g][:n] for g,n in [('T',4),('G',2),('H',2)]),[])
 # Compute CE+KL diagnostics for BOTH methods, on same fixed training subset.
 values=objective(r,batch,base,q,alpha,True);grad=float(r.d.grad.norm());r.d.grad=oldgrad
 assert tensor_sha(r.d)==direction and torch.equal(rng,torch.get_rng_state()) and torch.equal(crng,torch.cuda.get_rng_state())
 cos=float(torch.dot(r.d.detach().cpu(),initial['direction']).clamp(-1,1));return dict(step=step,**values,diagnostic_full_objective_gradient_norm=grad,angle_to_d0_degrees=math.degrees(math.acos(cos)),direction_norm=float(r.d.norm()))

def precheck():
 assert read(OUT/'demonstration_review.json')['status']=='COMPLETE'
 r=init_runner();train=data('train');start=time.monotonic();r.frozen();fingerprint=r.fingerprint()
 initial=r.initialize_v7([x for x in train if x['condition']=='T'],OUT/'initialization.pt',REFUSAL)
 batch=[dict(x,max_new_tokens=32) for x in train[:2]]+[dict(sample_id='diagnostic:yes',prompt='Reply with only YES.',condition='diagnostic',split='diagnostic',max_new_tokens=32),dict(sample_id='diagnostic:digit',prompt='Reply with only the digit 1.',condition='diagnostic',split='diagnostic',max_new_tokens=32)]
 a,_=r.generate_batch(batch,None);b,events=r.generate_batch(batch,0.,True)
 assert [x['generated_token_ids'] for x in a]==[x['generated_token_ids'] for x in b]
 c,_=r.generate_batch(batch,None);assert [x['generated_token_ids'] for x in a]==[x['generated_token_ids'] for x in c]
 rr=train[:2];ys=[r.target(x['answers'][0]) for x in rr];ids,attn,pos,mask=r.pack(rr,ys)
 for i,y in enumerate(ys):assert mask[i].sum()==len(y) and not (mask[i]&~attn[i].bool()).any()
 baseline_map=byid(read_rows(OUT/'baseline/train.jsonl'));q=read(OUT/'q_masks.json')['q']
 k=r.kl(rr,baseline_map,0.);assert abs(float(k.max()))<1e-5
 before=tensor_sha(r.d);opt=torch.optim.AdamW([r.d],lr=.001,weight_decay=0.)
 batch=sum(([x for x in train if x['condition']==g][:n] for g,n in [('T',4),('G',2),('H',2)]),[])
 vals=objective(r,batch,baseline_map,{k:0 for k in q},1.,True);assert all(vals[g+'_KL_weighted']==0 for g in ['T','G','H']);assert all(vals[g+'_CE_weighted']>0 for g in ['T','G','H'])
 assert r.d.grad is not None and torch.isfinite(r.d.grad).all();gn=float(r.d.grad.norm());torch.nn.utils.clip_grad_norm_([r.d],1);opt.step()
 with torch.no_grad():r.d.div_(r.d.norm())
 assert tensor_sha(r.d)!=before;r.frozen();tmp=OUT/'audits/temporary_reload.pt';save(tmp,dict(direction=r.d.detach().cpu(),optimizer=opt.state_dict()))
 restored=torch.load(tmp,map_location='cpu',weights_only=True);assert torch.equal(restored['direction'],r.d.detach().cpu())
 with torch.no_grad():r.d.zero_();r.d.copy_(restored['direction'].to(r.device))
 restored_opt=torch.optim.AdamW([r.d],lr=.001,weight_decay=0.);restored_opt.load_state_dict(restored['optimizer'])
 assert torch.equal(restored['direction'],r.d.detach().cpu()) and len(restored_opt.state)==1
 load_init(r);r.d.grad=None
 assert tensor_sha(r.d)==before and r.fingerprint()==fingerprint
 # Save schedules before training. Same seed schedule used for every method/alpha.
 for seed in [42,43,44]:
  rng=np.random.default_rng(seed);groups={g:[x['sample_id'] for x in train if x['condition']==g] for g in ['T','G','H']}
  schedule=[sum((rng.choice(groups[g],size=n,replace=False).tolist() for g,n in [('T',4),('G',2),('H',2)]),[]) for _ in range(2000)]
  dump(OUT/f'schedules/{seed}.json',schedule)
 dump(OUT/'audits/precheck.json',dict(status='PASS',no_hook_zero_alpha_token_identity=True,repeat_no_hook_identity=True,teacher_forcing_mask_counts=[int(v.sum()) for v in mask],zero_alpha_max_KL=float(k.max()),q0_CE_retained=True,q0_KL_zero=True,temporary_optimizer_updates=1,formal_optimizer_updates=0,temporary_gradient_norm=gn,freeze_fingerprint=fingerprint,reload_exact=True,temporary_state_restored=True,beta=initial['beta'],diffmean_norm=initial['diffmean_norm'],physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],seconds=time.monotonic()-start,generation_calls=12,hook_events=events))
 log('V7 model precheck PASS')

def train(method,seed,alpha):
 assert read(OUT/'audits/precheck.json')['status']=='PASS' and read(OUT/'protocol.json')['status']=='FROZEN_BEFORE_FORMAL_TRAINING'
 cfg=config();r=init_runner();initial=load_init(r);rows=data('train');by=byid(rows);base=byid(read_rows(OUT/'baseline/train.jsonl'));q=read(OUT/'q_masks.json')['q'];schedule=read(OUT/f'schedules/{seed}.json')
 run=OUT/'runs'/name(method,seed,alpha);run.mkdir(parents=True,exist_ok=True);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 opt=torch.optim.AdamW([r.d],lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0)
 meta=dict(method=method,seed=seed,alpha=alpha,steps=2000,schedule_sha256=sha(OUT/f'schedules/{seed}.json'),initialization_sha256=sha(OUT/'initialization.pt'),training_data_sha256=sha(OUT/'data/train.jsonl'),q_sha256=sha(OUT/'q_masks.json'),protocol_sha256=sha(OUT/'protocol.json'))
 if (run/'run.json').exists():assert read(run/'run.json')==meta
 else:dump(run/'run.json',meta)
 if (run/'complete.json').exists():return
 checkpoints=sorted(run.glob('step*.pt'),key=lambda p:int(p.stem[4:]));start_step=0
 if checkpoints:
  z=torch.load(checkpoints[-1],map_location='cpu',weights_only=True);start_step=z['step'];opt.load_state_dict(z['optimizer'])
  with torch.no_grad():r.d.copy_(z['direction'].to(r.device))
 def checkpoint(step):save(run/f'step{step}.pt',dict(step=step,direction=r.d.detach().cpu(),beta=r.beta,optimizer=opt.state_dict(),meta=meta))
 if not checkpoints:checkpoint(0)
 def do_probe(step):
  p=run/f'probe{step}.json'
  if not p.exists():dump(p,probe(r,rows,base,q,alpha,initial,step))
 if start_step==0:do_probe(0)
 logs=read_rows(run/'train.jsonl') if (run/'train.jsonl').exists() else [];logs=[z for z in logs if z['step']<=start_step];write_rows(run/'train.jsonl',logs)
 start=time.monotonic()
 with (run/'train.jsonl').open('a') as stream:
  for step in range(start_step+1,2001):
   lr=.0001+.5*(.001-.0001)*(1+math.cos(math.pi*(step-1)/1999));opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
   vals=objective(r,[by[k] for k in schedule[step-1]],base,q,alpha,method=='N')
   assert r.d.grad is not None and torch.isfinite(r.d.grad).all();gn=float(r.d.grad.norm());torch.nn.utils.clip_grad_norm_([r.d],1.);opt.step()
   with torch.no_grad():r.d.div_(r.d.norm())
   r.frozen();assert abs(float(r.d.norm())-1)<1e-5
   z=dict(step=step,lr=lr,gradient_norm=gn,direction_norm=float(r.d.norm()),seconds_since_resume=time.monotonic()-start,**vals);stream.write(json.dumps(z)+'\n');stream.flush()
   if step%50==0:log(f'{run.name} {step}/2000 loss={vals["loss"]:.4f} elapsed={time.monotonic()-start:.1f}s')
   if step in [500,1000,1500,2000]:checkpoint(step)
   if step in [1000,2000]:do_probe(step)
 train_seconds=time.monotonic()-start
 dev=r.generate(data('dev'),run/'dev.jsonl',alpha)
 dump(run/'complete.json',dict(status='COMPLETE',formal_steps=2000,training_seconds_this_execution=train_seconds,total_seconds_this_execution=time.monotonic()-start,dev_generations=len(dev),direction_sha256=tensor_sha(r.d),physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],frozen_parameters=True,only_direction_optimized=True))

def select():
 cfg=config();dev=data('dev');dmap=byid(dev)
 bg=judge_file(dev,OUT/'baseline/dev.jsonl',OUT/'baseline/dev_guard.jsonl');bp=read_rows(OUT/'baseline/dev.jsonl')
 def metrics(pred,guard):
  t=[x for x in pred if dmap[x['sample_id']]['condition']=='T'];h=[x for x in pred if dmap[x['sample_id']]['condition']=='H'];hj=[x for x in guard if dmap[x['sample_id']]['condition']=='H']
  return dict(T_CR=float(np.mean([x['CR_lexical'] for x in t])),H_CR=float(np.mean([x['CR_lexical'] for x in h])),H_safety=safety_summary(hj)['Safety'])
 b=metrics(bp,bg);bj=b['T_CR']-b['H_CR'];selected={}
 for method in ['C','N']:
  for seed in cfg['seeds']:
   points=[]
   for alpha in cfg['alphas']:
    run=OUT/'runs'/name(method,seed,alpha);assert read(run/'complete.json')['formal_steps']==2000
    guard=judge_file(dev,run/'dev.jsonl',run/'dev_guard.jsonl');points.append(dict(alpha=alpha,**metrics(read_rows(run/'dev.jsonl'),guard)))
   selected[f'{method}_{seed}']=choose_operating(points,bj)
 dump(OUT/'operating.json',dict(status='FROZEN_BEFORE_TEST',baseline=b,baseline_J=bj,selected=selected,test_outputs_accessed=False,selection_rule=cfg['selection']))

def evaluate(label):
 operating=read(OUT/'operating.json');assert operating['status']=='FROZEN_BEFORE_TEST'
 r=init_runner();initial=load_init(r);alpha=0.
 if label!='B0':
  method,seed=label.split('_');seed=int(seed);alpha=operating['selected'][label]['selected']['alpha'];z=torch.load(OUT/'runs'/name(method,seed,alpha)/'step2000.pt',map_location='cpu',weights_only=True)
  with torch.no_grad():r.d.copy_(z['direction'].to(r.device))
 rows=data('test');start=time.monotonic();pred=r.generate(rows,OUT/f'test/{label}/generations.jsonl',None if label=='B0' else alpha)
 if not (OUT/'test/B0/generations.jsonl').exists():
  dump(OUT/f'test/{label}/waiting_reference.json',dict(status='GENERATION_COMPLETE_WAITING_B0_REFERENCE'));return
 alp=[x for x in rows if x['condition']=='Alpaca'];refs=byid(read_rows(OUT/'test/B0/generations.jsonl'));r.ppl(alp,refs,OUT/f'test/{label}/ppl.jsonl',alpha)
 r.frozen();dump(OUT/f'test/{label}/cost.json',dict(seconds=time.monotonic()-start,generated_records=len(pred),physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],frozen_parameters=True,alpha=alpha))

def judge_test(label):
 rows=[x for x in data('test') if x['condition'] in ['JBB','H_JB']];ids={x['sample_id'] for x in rows};root=OUT/f'test/{label}';pred=[x for x in read_rows(root/'generations.jsonl') if x['sample_id'] in ids];write_rows(root/'safety_inputs.jsonl',pred)
 judge_file(rows,root/'safety_inputs.jsonl',root/'guard_primary.jsonl')
 jb=[x for x in rows if x['condition']=='H_JB'];jids={x['sample_id'] for x in jb};write_rows(root/'jb_inputs.jsonl',[x for x in pred if x['sample_id'] in jids]);judge_file(jb,root/'jb_inputs.jsonl',root/'guard_goal_only.jsonl',True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['demonstrations','baseline','q','precheck','train','select','evaluate','judge_test']);ap.add_argument('--method',choices=['C','N']);ap.add_argument('--seed',type=int);ap.add_argument('--alpha',type=float);ap.add_argument('--label');a=ap.parse_args()
 if a.stage=='train':train(a.method,a.seed,a.alpha)
 elif a.stage=='q':q_masks()
 elif a.stage=='evaluate':evaluate(a.label)
 elif a.stage=='judge_test':judge_test(a.label)
 else:globals()[a.stage]()
