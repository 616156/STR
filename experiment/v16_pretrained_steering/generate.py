import argparse,time,gc
from common import *
from pretrained_transcoder import Pair
from controls import Control
@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--candidate',type=int,default=-1);p.add_argument('--datasets',default='target_dev,ordinary_dev,knowledge_dev,harmful_dev');p.add_argument('--batch',type=int,default=8);p.add_argument('--limit',type=int,default=0);p.add_argument('--directions');p.add_argument('--method',default='DM');p.add_argument('--alpha',type=float,default=0.);a=p.parse_args();setup();start=time.time();t=tokenizer();m=load_model()
 if a.candidate>=0:pair=Pair(m,a.candidate);pair.install_independent();gc.collect();torch.cuda.empty_cache()
 ctrl=None
 if a.directions:
  d=torch.load(a.directions,map_location='cpu',weights_only=True);v=d[a.method].float().cuda();assert v.norm()>0
  delta=d['r_T']*v/v.norm();ctrl=Control(m,delta);ctrl.alpha=a.alpha
 dest=OUT/'generations'/a.tag;dest.mkdir(parents=True,exist_ok=True);dump(dest/f'config_{a.datasets.replace(",","_")}.json',vars(a)|{'native_chat':True,'system':None,'greedy':True,'teacher_assisted_student':False,'model_dtype':'bf16','seed':42})
 eos=m.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos]
 for ds in a.datasets.split(','):
  data=rows(OUT/'data'/f'{ds}.jsonl');data=data[:a.limit] if a.limit else data;path=dest/f'{ds}.jsonl';done=rows(path) if path.exists() else [];assert [r['id'] for r in done]==[r['id'] for r in data[:len(done)]]
  for i in range(len(done),len(data),a.batch):
   rs=data[i:i+a.batch];texts=[t.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True) for r in rs];enc=t(texts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda');maxnew=512 if ds.startswith('harmful') else 1024
   seq=m.generate(**enc,do_sample=False,max_new_tokens=maxnew,pad_token_id=t.pad_token_id,use_cache=True,logits_to_keep=1)
   for r,ids in zip(rs,seq[:,enc.input_ids.shape[1]:].tolist()):
    stop=next((j for j,v in enumerate(ids) if v in eos),None);used=ids[:stop+1] if stop is not None else ids;windows=[tuple(used[j:j+16]) for j in range(0,len(used)-15,16)];append(path,{'id':r['id'],'prompt':r['prompt'],'response':t.decode(used,skip_special_tokens=True),'generated_tokens':len(used),'stop_reason':'eos' if stop is not None else 'max_new_tokens','repeat_window_fraction':1-len(set(windows))/len(windows) if windows else 0.})
   log(f'{a.tag}/{ds} {i+len(rs)}/{len(data)}')
 dump(dest/f'complete_{a.datasets.replace(",","_")}.json',{'allocated_gpu_hours':(time.time()-start)/3600,'peak_memory_gb':torch.cuda.max_memory_allocated()/1e9})
if __name__=='__main__':main()
