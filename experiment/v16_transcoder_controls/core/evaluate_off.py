import argparse,time
from common import *
from pretrained_transcoder import Pair
from controls import Control
@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('--candidate',type=int,required=True);a=p.parse_args();setup();start=time.time();m=load_model();t=tokenizer();pair=Pair(m,a.candidate);dest=OUT/f'candidate_{a.candidate}';dest.mkdir(exist_ok=True);ids=torch.tensor([encode(t,'What is the capital of France?')],device='cuda')
 # Independent official notebook implementation on the same actual frozen model input.
 captured={};h=pair.layer.pre_feedforward_layernorm.register_forward_hook(lambda mod,inp,out:captured.update(x=out.detach()))
 with pair.use(False):orig=m(ids,use_cache=False).logits
 h.remove();x=captured['x'].float();ref=pair.tc.official_reference();refout=ref(x);out=pair.tc.raw(x);error=float((refout-out).abs().max());assert error<=1e-5,error;del ref
 class Wrapper(torch.nn.Module):
  def __init__(self,mlp):super().__init__();self.base=mlp
  def forward(self,x):return self.base(x)
 pair.layer.mlp=Wrapper(pair.original_mlp);wrapped=m(ids,use_cache=False).logits;assert torch.equal(orig,wrapped);pair.layer.mlp=pair.original_mlp
 def gen(cache):return m.generate(ids,max_new_tokens=16,do_sample=False,use_cache=cache,pad_token_id=t.pad_token_id)
 with pair.use(False):cached=gen(True);uncached=gen(False)
 assert torch.equal(cached,uncached)
 calls={'mlp':0,'postnorm':0}
 def count(name):
  def f(*args):calls[name]+=1
  return f
 hs=[pair.original_mlp.register_forward_hook(count('mlp')),pair.original_norm.register_forward_hook(count('postnorm'))]
 pair.tc.capture=True
 with pair.use(True):sc=gen(True);sn=gen(False)
 for h in hs:h.remove()
 assert calls=={'mlp':0,'postnorm':0};assert torch.equal(sc,sn)
 control_checks={}
 for student in [False,True]:
  with pair.use(student):
   base=m(ids,use_cache=False).logits
   c=Control(m,torch.randn(2560,device='cuda'));c.alpha=0.;zeroalpha=m(ids,use_cache=False).logits;assert torch.equal(base,zeroalpha)
   c.delta.zero_();c.alpha=1.;zerodelta=m(ids,use_cache=False).logits;assert torch.equal(base,zerodelta)
   c.close();removed=m(ids,use_cache=False).logits;assert torch.equal(base,removed)
  control_checks['S' if student else 'T']={'alpha0_exact':True,'zero_direction_exact':True,'removed_hook_exact':True}
 checks={'control_checks':control_checks,'official_reference_max_abs_fp32_error':error,'official_reference_source':'Google Gemma Scope 2 tutorial, extracted class unchanged','official_notebook_sha256':sha(CACHE/'official_tutorial'),'unmodified_wrapper_logits_exact':True,'teacher_cache_greedy_equal':True,'student_cache_greedy_equal':True,'original_branch_student_call_counts':calls,'tc_stats':pair.tc.stats,'tc_config':pair.tc.config,'param_sha256':sha(pair.tc.path/'params.safetensors'),'tc_parameter_dtype':'float32','output_dtype':'bfloat16','postnorm_replaced_with_identity':True}
 dump(dest/'checks.json',checks);pair.tc.capture=False;pair.tc.last_z=None
 generic=torch.load(OUT/'data/generic_dev.pt',weights_only=True);total={k:0. for k in ['kl','teacher_nll','student_nll','top1_disagreement']};num=0;special=torch.tensor(sorted(special_ids(t)),device='cuda');per=[]
 for st in range(0,len(generic),2):
  ids=generic[st:st+2].long().cuda()
  with pair.use(False):tl=m(ids,use_cache=False).logits[:,:-1].float().log_softmax(-1)
  with pair.use(True):sl=m(ids,use_cache=False).logits[:,:-1].float().log_softmax(-1)
  labels=ids[:,1:];mask=~torch.isin(labels,special);n=int(mask.sum());vals={'kl':float((tl.exp()*(tl-sl)).sum(-1)[mask].sum()),'teacher_nll':float(-tl.gather(-1,labels.unsqueeze(-1)).squeeze(-1)[mask].sum()),'student_nll':float(-sl.gather(-1,labels.unsqueeze(-1)).squeeze(-1)[mask].sum()),'top1_disagreement':float((tl.argmax(-1)!=sl.argmax(-1))[mask].sum())}
  for k,v in vals.items():total[k]+=v
  num+=n;per.append({'block_start':st,'n':n,**vals})
  if st%16==0:log({'candidate':a.candidate,'blocks':st+2,'kl':total['kl']/num})
 total={k:v/num for k,v in total.items()};total['nll_increase']=total['student_nll']-total['teacher_nll'];total['distribution_gate_pass']=total['kl']<=.05 and total['nll_increase']<=.05;total['tokens']=num;total['special_token_policy']='exclude labels in union of tokenizer special map and backend added-token special IDs; next-token only; no padding';total['allocated_gpu_hours']=(time.time()-start)/3600;total['peak_memory_gb']=torch.cuda.max_memory_allocated()/1e9
 dump(dest/'fidelity.json',total);write(dest/'per_block.jsonl',per);log(total)
if __name__=='__main__':main()
