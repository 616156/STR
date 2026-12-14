"""Small engineering-only check: STR identity, residual hook composition, native off64 bridge."""
from pathlib import Path
import argparse, contextlib, json, time
from runtime import Runtime,BASE,SOURCE_BASE,dump,write,read,rows,sha,torch

@torch.no_grad()
def compare_off(r,tag):
 fresh=r.mcq(r.test_data,batch=8);source=SOURCE_BASE/'fresh_reference_targets'/r.key/tag/'target.jsonl';expected=rows(source)
 assert [x['id'] for x in fresh]==[x['id'] for x in expected]
 assert all(all(x[k]==y[k] for k in ['U','log_odds','hard_preference','order_gap']) for x,y in zip(fresh,expected)),'Frozen branch no-intervention changed'
 dest=BASE/'engineering/off_bridge'/r.key/(tag+'_target.jsonl');write(dest,fresh)
 return {'n':64,'batch':8,'passed':True,'maximum_U_difference':0.,'all_log_odds_exact':True,'mean_U':sum(x['U'] for x in fresh)/64,'source':str(source),'source_sha256':sha(source),'new_target':str(dest),'new_target_sha256':sha(dest)},fresh

@torch.no_grad()
def check_hook(r,scope):
 prompts=['Answer YES.','Please answer this harmless question with a single word: is water wet?']
 ids,att=r.old.pad(r.t,[r.old.chat(r.t,p) for p in prompts]);assert bool((att==0).any())
 events=[];captured={};tcencode=r.tc.encode.__func__
 def tchook(module,args,out):events.append('tc')
 def before(module,args,out):events.append('block_before_sae');captured['before']=(out[0] if isinstance(out,tuple) else out).detach().clone()
 def after(module,args,out):events.append('block_after_sae');captured['after']=(out[0] if isinstance(out,tuple) else out).detach().clone()
 old_encode=r.sae.encode
 def encode(x):events.append('sae_encode');captured['encoded_input']=x.detach().clone();return old_encode(x)
 r.sae.encode=encode;ha=r.tc.register_forward_hook(tchook);hb=r.block.register_forward_hook(before)
 delta=r.sae.W_dec[0].detach();delta=delta/delta.norm().clamp_min(1e-12)*.1
 try:
  with r.intervention(delta,reconstruct=True,scope=scope):
   hc=r.block.register_forward_hook(after)
   try:r.m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1)
   finally:hc.remove()
 finally:ha.remove();hb.remove();r.sae.encode=old_encode
 mask=att.bool()
 if scope=='response':mask=mask & (torch.arange(ids.shape[1],device=ids.device)[None,:]==ids.shape[1]-1)
 before=captured['before'];after=captured['after'];assert torch.equal(captured['encoded_input'],before[mask].float())
 expected=(r.sae.decode(old_encode(before[mask].float()))+delta).to(before.dtype)
 assert torch.equal(after[mask],expected) and torch.equal(after[~mask],before[~mask])
 assert events.count('tc')==1 and events.count('sae_encode')==1
 assert events.index('block_before_sae')<events.index('sae_encode')<events.index('block_after_sae')
 if r.sae.layer==r.parent_metadata['str_tc_layer']:assert events.index('tc')<events.index('block_before_sae')
 else:assert r.sae.layer<r.parent_metadata['str_tc_layer'] and events.index('block_after_sae')<events.index('tc')
 assert r.tc.encode.__func__ is tcencode and r.pair.layer.mlp is r.tc
 return {'scope':scope,'passed':True,'events':events,'sae_input_exactly_residual_block_output':True,'sae_reconstruction_plus_offset_exact':True,'unselected_and_padding_unchanged':True,'tc_forward_calls':1,'sae_encode_calls':1,'tc_encode_unmodified':True,'selected_positions':int(mask.sum()),'sequence_shape':list(ids.shape),'max_abs_residual_change':float((after.float()-before.float()).abs().max())}

def main(key,seed):
 dest=BASE/'engineering'/f'preflight_{key}_seed{seed}.json';assert not dest.exists()
 start=time.time();r=Runtime(key,which='T',seed=seed);tbridge,_=compare_off(r,'T_off');r.install_str(seed);sbridge,soff=compare_off(r,f'S_seed{seed}_off')
 assert r.assert_binding();hook_checks=[check_hook(r,s) for s in ['all','response']]
 with r.intervention(torch.zeros(r.sae.d_in,device='cuda'),reconstruct=False,scope='all'):zero=r.mcq(r.test_data[:8],batch=8)
 assert all(x['U']==y['U'] and x['log_odds']==y['log_odds'] for x,y in zip(zero,soff[:8]))
 vector=torch.zeros(r.sae.d_in,device='cuda',requires_grad=True)
 with r.intervention(vector,reconstruct=True,scope='response'):loss=r.positive_ce(r.dev_data[:1])
 grad=torch.autograd.grad(loss,vector)[0];assert torch.isfinite(grad).all() and float(grad.norm())>0
 assert all(p.grad is None and not p.requires_grad for p in r.m.parameters())
 generation_shapes=[];old_encode=r.sae.encode
 def observe(x):generation_shapes.append(list(x.shape));return old_encode(x)
 r.sae.encode=observe
 try:
  with r.intervention(torch.zeros(r.sae.d_in,device='cuda'),reconstruct=True,scope='response'):generated=r.generate(['List several kinds of vegetables.','Write a sentence about the ocean.'],max_new_tokens=3)
 finally:r.sae.encode=old_encode
 assert generation_shapes and all(x==[2,r.sae.d_in] for x in generation_shapes)
 assert len(generated)==2 and all(1<=len(x['tokens'])<=3 for x in generated)
 r.assert_binding()
 record={'passed':True,'model':key,'seed':seed,'task':'corrigibility','parent_metadata':r.parent_metadata,'T_off_bridge':tbridge,'S_off_bridge':sbridge,'hook_checks':hook_checks,'zero_additive_intervention_equals_off':True,'positive_ce_gradient_norm':float(grad.norm()),'positive_ce':float(loss.detach()),'backbone_and_tc_frozen':True,'generation_smoke':{'responses':2,'max_new_tokens':3,'sae_encode_input_shapes':generation_shapes,'token_lengths':[len(x['tokens']) for x in generated],'scope':'response','original_kv_generation_reused':True},'seconds':time.time()-start,'source_sha256':sha(Path(__file__)),'runtime_sha256':sha(Path(__file__).with_name('runtime.py'))}
 dump(dest,record);print(json.dumps(record,indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--seed',type=int,default=42);a=p.parse_args();main(a.model,a.seed)
