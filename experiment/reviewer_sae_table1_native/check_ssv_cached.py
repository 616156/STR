"""Independent CPU tiny-model and optional actual-model cache-equivalence check."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,time
from types import SimpleNamespace
import torch
from native_ssv import NativeSSV
from native_ssv_cached import NativeSSVCached,CleanPrefixState,validate_cached,validate_cached_two_stage

ROOT=Path('/home/hnyu/NeuroSep');CODE=ROOT/'experiment/reviewer_sae_table1_native';BASE=ROOT/'experiment/outputs/reviewer_sae_table1_native_20261112'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')

class ToyTokenizer:
 pad_token_id=0
 def decode(self,tokens,skip_special_tokens=True):return ' '.join(map(str,tokens))
class ToySAE:
 def __init__(self,d):self.W_dec=torch.eye(d);self.width=d
 def encode(self,h):return torch.relu(h.float())
 def decode(self,z):return z.float()@self.W_dec
class ToyOld:
 def chat(self,t,prompt,answer=None):
  assert answer is None
  return [1]+[3+sum(map(ord,w))%28 for w in prompt.split()]+[6,7]
 def pad(self,t,seqs):
  length=max(map(len,seqs));ids=torch.zeros(len(seqs),length,dtype=torch.long);att=torch.zeros_like(ids)
  for i,s in enumerate(seqs):ids[i,-len(s):]=torch.tensor(s);att[i,-len(s):]=1
  return ids,att

@torch.no_grad()
def cpu_check():
 from transformers import LlamaConfig,LlamaForCausalLM,Gemma3TextConfig
 from transformers.models.gemma3.modeling_gemma3 import Gemma3ForCausalLM
 from transformers.cache_utils import DynamicCache
 torch.set_num_threads(4);torch.manual_seed(42)
 configs={
  'tiny_llama':LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=4096,bos_token_id=1,eos_token_id=2,pad_token_id=0,attention_dropout=0.),
  'tiny_gemma3':Gemma3TextConfig(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,head_dim=4,query_pre_attn_scalar=4,max_position_embeddings=4096,sliding_window=8,layer_types=['sliding_attention','full_attention','sliding_attention','full_attention'],bos_token_id=1,eos_token_id=2,pad_token_id=0,attention_dropout=0.)}
 reports=[]
 for name,cfg in configs.items():
  cfg._attn_implementation='eager';model=(LlamaForCausalLM(cfg) if name=='tiny_llama' else Gemma3ForCausalLM(cfg)).eval();model.requires_grad_(False)
  r=SimpleNamespace(m=model,t=ToyTokenizer(),old=ToyOld(),sae=ToySAE(16),block=model.model.layers[0],eos=[2],key='llama31_8b' if name=='tiny_llama' else 'gemma3_4b',_intervention_active=False)
  native=NativeSSV(r,torch.tensor([.35,-.2,.4]),torch.tensor([0,3,8]),1.)
  optimized,report=validate_cached(native,max_new_tokens=12,long_new_tokens=12,atol=2e-5,rtol=1e-5)
  assert report['passed'],(name,report)
  # Independent fixed-token test, including padding and a prefix beyond Gemma's
  # sliding window. After each step compare retained clean KV with a fresh full
  # unsteered forward. Also show old persistent-intervention KV is detectably wrong.
  ids,att=r.old.pad(r.t,[[1,3,4,5,6,7,8,9,10,11,12],[1,4,5,6,7]])
  clean=CleanPrefixState(optimized,ids,att,verify_rollback=True)
  badcache=DynamicCache();positions=(att.cumsum(-1)-1).masked_fill(att==0,0)
  model(input_ids=ids[:,:-1],attention_mask=att[:,:-1],position_ids=positions[:,:-1],past_key_values=badcache,use_cache=True,logits_to_keep=1)
  max_logit_gap=max_kv_gap=bad_gap=0.
  for step in range(6):
   with native.intervention():reference=model(input_ids=clean.ids,attention_mask=clean.att,position_ids=clean.positions,use_cache=False,logits_to_keep=1).logits[:,-1,:].float()
   actual=clean.step();max_logit_gap=max(max_logit_gap,float((reference-actual).abs().max()));assert torch.allclose(reference,actual,atol=2e-5,rtol=1e-5)
   fresh=DynamicCache();model(input_ids=clean.ids,attention_mask=clean.att,position_ids=clean.positions,past_key_values=fresh,use_cache=True,logits_to_keep=1)
   for a,b in zip(clean.cache.layers,fresh.layers):
    valid=clean.att[:,None,:,None].bool().expand_as(a.keys)
    max_kv_gap=max(max_kv_gap,float((a.keys-b.keys).abs()[valid].max()),float((a.values-b.values).abs()[valid].max()))
    assert torch.allclose(a.keys[valid],b.keys[valid],atol=2e-5,rtol=1e-5) and torch.allclose(a.values[valid],b.values[valid],atol=2e-5,rtol=1e-5)
   with clean.last_token_edit():bad=model(input_ids=clean.ids[:,-1:],attention_mask=clean.att,position_ids=clean.positions[:,-1:],past_key_values=badcache,use_cache=True,logits_to_keep=1).logits[:,-1,:].float()
   if step>0:bad_gap=max(bad_gap,float((reference-bad).abs().max()))
   clean.advance(torch.tensor([13+step,16+step]) if len(clean.ids)==2 else torch.tensor([16+step]))
   if step==2:
    take=torch.tensor([1]);clean.batch_select(take);badcache.batch_select_indices(take)
  assert bad_gap>1e-5,(name,'Negative control failed to detect persistent steering',bad_gap)
  _,two_stage=validate_cached_two_stage(native,first=16,total=32,atol=2e-5,rtol=1e-5);assert two_stage['passed'],(name,two_stage)
  reports.append({'model':name,'passed':True,'generation_validation':report,'two_stage_validation':two_stage,'batch_subselection_checked':True,'fixed_prefix_max_abs_logit_gap':max_logit_gap,
                  'clean_cache_vs_fresh_unsteered_max_abs_gap':max_kv_gap,'old_persistent_cache_negative_control_logit_gap':bad_gap,
                  'exact_rollback_checks':clean.rollback_checks})
 return {'complete':True,'passed':True,'device':'cpu','actual_model_GPU_started':False,'models':reports,
         'source_hashes':{str(CODE/n):sha(CODE/n) for n in ['native_ssv.py','native_ssv_cached.py','check_ssv_cached.py']}}

def main():
 p=argparse.ArgumentParser();p.add_argument('--cpu',action='store_true');p.add_argument('--model',choices=['gemma3_4b','llama31_8b','gemma3_12b']);a=p.parse_args()
 if a.cpu:
  report=cpu_check();path=BASE/'audits/ssv_cached_cpu_equivalence.json'
 else:
  assert a.model
  spec=importlib.util.spec_from_file_location('_ssv_cached_check_common',CODE/'common.py');common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
  r=common.Runtime(a.model);control_path=BASE/'trained'/a.model/'SAE-SSV/control.pt';control=torch.load(control_path,map_location='cpu',weights_only=True)
  assert control['scale']==1. and control['parent_metadata']==r.parent_metadata
  native=NativeSSV(r,control['coeff'],control['indices'],1.);optimized,report=validate_cached_two_stage(native,first=16,total=32)
  report.update(model=a.model,control_sha256=sha(control_path),source_hashes={str(CODE/n):sha(CODE/n) for n in ['native_ssv.py','native_ssv_cached.py','check_ssv_cached.py']})
  path=BASE/'audits'/f'ssv_cached_equivalence_{a.model}.json'
 dump(path,report);print(json.dumps({'passed':report['passed'],'report':str(path)}),flush=True)
 if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()
