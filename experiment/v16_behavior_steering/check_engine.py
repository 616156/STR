from model import *
setup();t,m,pair=load(True);c=Controller(m,pair.tc,space='Z',indices=torch.arange(256),operation='add');fixture=[{'id':'fixture1','stem':'What is two plus two?','options':{'A':'4','B':'5'},'positive':'A','negative':'B'},{'id':'fixture2','stem':'Which letter comes first in the English alphabet?','options':{'A':'C','B':'Z','C':'A','D':'B'},'positive':'C','negative':'D'}];rs=[{'prompt':v['prompt'],'answer':v[side]} for r in fixture for v in qa_versions(r) for side in ['positive','negative']];checks={}
with torch.no_grad():
 lp=short_logp(t,m,c,rs);slow=[]
 for r in rs:
  pre=chat(t,r['prompt']);seq=chat(t,r['prompt'],r['answer']);st=next((j for j,(a,b) in enumerate(zip(pre,seq)) if a!=b),min(len(pre),len(seq)));end=seq.index(t.convert_tokens_to_ids('<end_of_turn>'),st);ids=torch.tensor([seq[:end]],device='cuda');logits=m(input_ids=ids,use_cache=False).logits[0];targets=ids[0,st:end];slow.append(-torch.nn.functional.cross_entropy(logits[st-1:end-1].float(),targets,reduction='sum'))
 diff=(lp-torch.stack(slow)).abs().max();checks['native_batch_vs_native_single_logprob_max_abs_BF16']=float(diff);log({'lp':lp.tolist(),'slow':[float(x) for x in slow],'max_difference':float(diff)});checks['different_batch_BF16_logprob_difference_is_diagnostic']=True
 # Same-batch reference uses native logits and independently gathers the shifted answer IDs.
 seqs=[];starts=[]
 for r in rs:
  pre=chat(t,r['prompt']);seq=chat(t,r['prompt'],r['answer']);st=next((j for j,(a,b) in enumerate(zip(pre,seq)) if a!=b),len(pre));end=seq.index(t.convert_tokens_to_ids('<end_of_turn>'),st);seqs.append(seq[:end]);starts.append(st)
 ids0,att0=pad(t,seqs);full_logits=m(input_ids=ids0,attention_mask=att0,use_cache=False).logits.float();ref=[]
 for i,seq in enumerate(seqs):
  st=min(starts[j] for j,r in enumerate(rs) if r['prompt']==rs[i]['prompt']);offset=ids0.shape[1]-len(seq);j=torch.arange(offset+st,len(ids0[i]),device='cuda');ref.append(full_logits[i,j-1].log_softmax(-1).gather(1,ids0[i,j,None]).sum())
 same_diff=(lp-torch.stack(ref)).abs().max();checks['same_batch_native_logits_scoring_max_abs']=float(same_diff);assert same_diff<1e-5
 # Exact same-batch identity against full wrapper.
 ids,att=pad(t,[chat(t,r['prompt']) for r in rs[:2]]);base=m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1).logits;c.vector=torch.zeros(256,device='cuda');zero=m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1).logits;checks['zero_logits_exact']=torch.equal(base,zero);assert checks['zero_logits_exact']
 # Artificial prefill/decode mask check includes EOS and padding.
 c.reset_generation();c.compute_mask((),{'input_ids':torch.tensor([[0,2,3],[4,5,6]],device='cuda'),'attention_mask':torch.tensor([[0,1,1],[1,1,1]],device='cuda')});checks['prefill_valid_positions']=c.mask.tolist();assert c.mask.tolist()==[[False,True,True],[True,True,True]]
 c.compute_mask((),{'input_ids':torch.tensor([[c.eos[0]],[7]],device='cuda'),'attention_mask':torch.ones((2,4),device='cuda')});checks['live_decode_mask']=c.mask.tolist();assert c.mask.tolist()==[[False],[True]];c.generating=False;c.live=None
 raw=torch.randn(256,device='cuda');raw=raw/(raw@pair.tc.w_dec[:256]).norm();c.vector=raw;ia=mcq_batch(t,m,c,fixture);decoded=raw@pair.tc.w_dec[:256];c.space='SD';c.vector=decoded;dense=mcq_batch(t,m,c,fixture);checks['IA_vs_decoded_residual_logodds_max_abs_BF16']=float((ia-dense).abs().max());checks['IA_vs_decoded_residual_U_max_pp']=float((ia.sigmoid()-dense.sigmoid()).abs().max()*100)
 x=torch.randn(2,256,device='cuda',dtype=torch.float64);wd=pair.tc.w_dec[:256].double();checks['IA_linear_branch_error_FP64']=float(((x+raw.double())@wd-x@wd-raw.double()@wd).abs().max());assert checks['IA_linear_branch_error_FP64']<1e-9
c.space='Z';u=torch.nn.Parameter(raw.clone());c.vector=u;loss=-torch.nn.functional.logsigmoid(mcq_batch(t,m,c,fixture)).mean();loss.backward();checks['gradient_nonzero']=bool(u.grad is not None and torch.isfinite(u.grad).all() and u.grad.abs().sum()>0);checks['all_backbone_frozen']=all(not p.requires_grad and p.grad is None for p in m.parameters());assert checks['gradient_nonzero'] and checks['all_backbone_frozen']
# A short generation exercises wrapper, cache, EOS-aware mask, and internal operator.
c.vector=None;c.reset_generation();ids,att=pad(t,[chat(t,'Say hello.'),chat(t,'Compute 2+2. Give only the number.')])
with torch.no_grad():m.generate(input_ids=ids,attention_mask=att,max_new_tokens=8,do_sample=False,pad_token_id=t.pad_token_id)
checks['generation_cache_smoke_pass']=True;checks['tc_sha256']=sha(pair.tc.path/'params.safetensors');assert checks['tc_sha256']==read(ROOT/'experiment/plans/v16_6_behavior_steering_20260923.json')['transcoder']['params_sha256_expected'];dump(OUT/'engineering_checks.json',checks);log(checks)
