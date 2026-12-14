"""Train-only check of whether the first SSV configuration improves positive-answer NLL."""
from common import *
import argparse
from pretrained_transcoder import Pair
from controls import Control,teacher_batch,answer_nll
@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument("--directions",default=str(OUT/"directions/T/directions.pt"));p.add_argument("--output",default="training_scale_diagnostic.json");p.add_argument("--candidate",type=int,default=-1);a=p.parse_args();setup();start=time.time();m=load_model();
 if a.candidate>=0:pair=Pair(m,a.candidate);pair.install_independent()
 t=tokenizer();d=torch.load(a.directions,weights_only=True);ctrl=Control(m);data=rows(OUT/'data/pairs.jsonl')[:16];result={}
 for name,v in [('off',None),('DM_initial',.1*d['r_T']*d['DM']/d['DM'].norm()),('SSV_final',d['SSV'])]:
  ctrl.delta=None if v is None else v.cuda();ctrl.alpha=1.;vals=[]
  for i in range(0,16,4):
   ids,att,starts,mask=teacher_batch(t,data[i:i+4],2048);ctrl.starts=starts;logits=m(ids,attention_mask=att,use_cache=False).logits;vals.append(float(answer_nll(logits,ids,mask)))
  result[name]={'positive_NLL':sum(vals)/len(vals),'vector_norm':float(v.norm()) if v is not None else 0.}
 dump(OUT/a.output,{'candidate':a.candidate,'data':'first16 fixed training pairs; not dev/test','results':result,'allocated_gpu_hours':(time.time()-start)/3600});log(result)
if __name__=='__main__':main()
