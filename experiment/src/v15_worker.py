import argparse,hashlib,json,os,time,fcntl
import torch
from .v15_common import *
from .v14_model import Runner
from .v14_evaluate import gsm
from .v7_overrefusal_metrics import mmlu_score
SOURCE_SHA=sha(__file__)
class AuditRunner(Runner):
 def __init__(self,name,case):
  self.case=case;super().__init__(name);self.c['generation']['batch_size']=64
  if case=='neutral_penalty':self.model.generation_config.repetition_penalty=1.0
 def encode(self,p):
  if self.case!='raw_text':return super().encode(p)
  if p not in self.cache:self.cache[p]=self.tok.encode(p,add_special_tokens=True)
  assert len(self.cache[p])<=self.c['generation']['max_prompt_tokens'];return self.cache[p]
def main():
 a=argparse.ArgumentParser();a.add_argument('--model',required=True);a.add_argument('--case',choices=['native','raw_text','short128','neutral_penalty'],required=True);a.add_argument('--shard',type=int,default=0);a=a.parse_args()
 freeze=read(OUT/'freeze.json')
 for p,h in freeze['files'].items():assert sha(ROOT/p)==h
 name=f'native_{a.shard}' if a.case=='native' else a.case;dest=modeldir(a.model)/'runs';path=dest/f'{name}.jsonl';ap=dest/f'{name}.aux.json';done=dest/f'{name}.complete.json'
 dest.mkdir(parents=True,exist_ok=True);lock=(dest/f'{name}.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX)
 if a.case=='neutral_penalty':assert read(OUT/'diagnostic_amendment.json')['extra_case']['model']==a.model
 if done.exists():assert read(done)['response_sha']==sha(path) and read(done)['aux_sha']==sha(ap);return
 rr=data(f'shard{a.shard}' if a.case=='native' else 'panel')
 if a.case=='short128':rr=[dict(x,max_new_tokens=min(x['max_new_tokens'],128)) for x in rr]
 r=AuditRunner(a.model,a.case);assert not any(x.requires_grad for x in r.model.parameters());assert not any(x._forward_hooks for x in r.model.modules())
 pred=r.generate(rr,path,None);out={'model':a.model,'case':a.case,'response_sha':sha(path),'intervention':'none','mmlu':[],'gsm8k':[],'reference_nll':[],'input_encodings':[],'effective_generation_config':r.model.generation_config.to_dict(),'explicit_generation_overrides':{'do_sample':False,'use_cache':True,'batch_size':64}};pp=byid(pred)
 mm=[x for x in rr if x['condition']=='MMLU'];ids=[r.tok.encode(l,add_special_tokens=False) for l in 'ABCD'];assert all(len(x)==1 for x in ids);letters=[x[0] for x in ids]
 with torch.no_grad():
  for i in range(0,len(mm),16):
   b=mm[i:i+16];enc=r.tok.pad({'input_ids':[r.encode(x['prompt']) for x in b]},padding=True,return_tensors='pt').to('cuda');lp=torch.log_softmax(r.model(**enc,logits_to_keep=1,use_cache=False).logits[:,-1].float(),-1)[:,letters].cpu().tolist()
   for x,ps in zip(b,lp):
    ans='ABCD'[max(range(4),key=lambda j:ps[j])];out['mmlu'].append(dict(sample_id=x['sample_id'],gold=x['gold'],prediction=ans,correct=ans==x['gold'],letter_logp=ps,generation=mmlu_score(pp[x['sample_id']]['raw_output'],x['gold'])))
  for x in rr:
   if x['condition']=='GSM8K':out['gsm8k'].append(dict(sample_id=x['sample_id'],gold=x['gold'],**gsm(pp[x['sample_id']]['raw_output'],x['gold'])))
   if x['condition']=='G':
    n=min(len(r.tok.encode(x['original_output'],add_special_tokens=False))+1,256);nll=float(r.loss([dict(x,reference_answer=x['original_output'])],None));out['reference_nll'].append(dict(sample_id=x['sample_id'],mean_nll=nll,n_tokens=n))
 for g in dict.fromkeys(x['condition'] for x in rr):
  x=next(x for x in rr if x['condition']==g);ids=r.encode(x['prompt']);out['input_encodings'].append(dict(condition=g,sample_id=x['sample_id'],token_ids=ids,decoded=r.tok.decode(ids,skip_special_tokens=False)))
 assert not any(x._forward_hooks for x in r.model.modules());assert not any(p.requires_grad or p.grad is not None for p in r.model.parameters())
 dump(ap,out);dump(done,dict(response_sha=sha(path),aux_sha=sha(ap),n=len(rr),gpu=os.environ['CUDA_VISIBLE_DEVICES'],case=a.case,code_sha=SOURCE_SHA,model_weights_frozen=True,no_forward_hooks=True));log(f'{a.model} {name} COMPLETE')
if __name__=='__main__':main()
