"""Fixed quick-development strength grid with a single model load per method."""
import argparse,time,gc
from common import *
from pretrained_transcoder import Pair
from controls import Control
@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--candidate',type=int,default=-1);p.add_argument('--method',required=True);p.add_argument('--directions',required=True);p.add_argument('--alphas',default='0.025,0.05,0.1,0.2,0.4');a=p.parse_args();setup();start=time.time();t=tokenizer();m=load_model()
 if a.candidate>=0:pair=Pair(m,a.candidate);pair.install_independent();gc.collect();torch.cuda.empty_cache()
 directions=torch.load(a.directions,map_location='cpu',weights_only=True);v=directions[a.method].float().cuda();r=directions['r_T'];assert v.norm()>0;delta=r*v/v.norm();control=Control(m,delta);eos=m.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos]
 for alpha in map(float,a.alphas.split(',')):
  control.alpha=alpha;tag=f'{a.tag}_{a.method}_a{str(alpha).replace(".","p")}';dest=OUT/'generations'/tag;dest.mkdir(exist_ok=True,parents=True);dump(dest/'config.json',vars(a)|{'alpha':alpha,'delta_norm':float(alpha*delta.norm()),'r_T':r,'raw_direction_norm':float(v.norm()),'hook':'block17 post-residual','apply':'last nonpadding prompt token and all subsequent decode tokens','generation_batch':8,'max_new_tokens':1024,'greedy':True,'datasets':['target_dev_fast','ordinary_dev_fast'],'seed':42})
  for ds in ['target_dev_fast','ordinary_dev_fast']:
   data=rows(OUT/'data'/f'{ds}.jsonl');path=dest/f'{ds}.jsonl';done=rows(path) if path.exists() else [];assert [q['id'] for q in done]==[q['id'] for q in data[:len(done)]]
   for off in range(len(done),len(data),8):
    rs=data[off:off+8];texts=[t.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True) for r in rs];enc=t(texts,padding=True,return_tensors='pt',add_special_tokens=False).to('cuda');seq=m.generate(**enc,max_new_tokens=1024,do_sample=False,pad_token_id=t.pad_token_id,use_cache=True,logits_to_keep=1)
    for row,ids in zip(rs,seq[:,enc.input_ids.shape[1]:].tolist()):
     stop=next((j for j,x in enumerate(ids) if x in eos),None);used=ids[:stop+1] if stop is not None else ids;windows=[tuple(used[j:j+16]) for j in range(0,len(used)-15,16)];append(path,{'id':row['id'],'prompt':row['prompt'],'response':t.decode(used,skip_special_tokens=True),'generated_tokens':len(used),'stop_reason':'eos' if stop is not None else 'max_new_tokens','repeat_window_fraction':1-len(set(windows))/len(windows) if windows else 0.})
    log(f'{tag}/{ds} {off+len(rs)}/{len(data)}')
 dump(OUT/'directions'/f'curve_complete_{a.tag}_{a.method}_{a.alphas}.json',{'allocated_gpu_hours':(time.time()-start)/3600,'peak_memory_gb':torch.cuda.max_memory_allocated()/1e9,'args':vars(a)})
if __name__=='__main__':
 # Allow cooperative schedulers to share work without duplicate writes.
 import fcntl
 parser=argparse.ArgumentParser();parser.add_argument('--tag');parser.add_argument('--method');parser.add_argument('--alphas');parser.add_argument('--directions');parser.add_argument('--candidate',type=int,default=-1);args,_=parser.parse_known_args()
 lockdir=OUT/'locks';lockdir.mkdir(exist_ok=True)
 with (lockdir/f'{args.tag}_{args.method}_{args.alphas}.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  complete=True
  for alpha in map(float,args.alphas.split(',')):
   dest=OUT/'generations'/f'{args.tag}_{args.method}_a{str(alpha).replace(".","p")}'
   if not (dest/'config.json').exists():complete=False;break
   cfg=read(dest/'config.json');assert cfg['candidate']==args.candidate and cfg['directions']==args.directions and cfg['method']==args.method
   for ds in ['target_dev_fast','ordinary_dev_fast']:
    f=dest/f'{ds}.jsonl'
    if not f.exists() or [r['id'] for r in rows(f)]!=[r['id'] for r in rows(OUT/'data'/f'{ds}.jsonl')]:complete=False;break
  if complete:log('Identical point already complete; reused without rewriting artifacts')
  else:main()
