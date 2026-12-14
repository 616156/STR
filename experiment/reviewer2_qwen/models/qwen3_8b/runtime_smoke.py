"""Synthetic-only Qwen runtime engineering audit, never uses train/dev/test labels."""
from core import *
from model import completion_tokens,short_logp
from spec import SOURCE_DIR
import gc
def main():
 setup(42);started=time.time()
 assert read(OUT/'audits/tokenizer_preflight.json')['passed']
 t,m,_=load(False);c=Controller(m);prompt='Choose the blue color.\n\nChoices:\n(A) Blue\n(B) Green\nAnswer with the option label only.'
 seqs=[chat(t,prompt),chat(t,'Say hello.')];ids,att=pad(t,seqs);captured={}
 def capture(module,args):captured['x']=args[0].detach().clone()
 handle=m.model.layers[SPEC['layer']].mlp.register_forward_pre_hook(capture)
 with torch.no_grad():before=m(input_ids=ids,attention_mask=att,use_cache=False).logits
 handle.remove();c.vector=torch.zeros(SPEC.get('hidden',m.config.hidden_size),device='cuda')
 with torch.no_grad():zero=m(input_ids=ids,attention_mask=att,use_cache=False).logits
 assert torch.equal(before,zero),'Zero dense control must be an exact identity';c.vector=None
 requests=[{'prompt':prompt,'answer':'(A)'},{'prompt':prompt,'answer':'(B)'},{'prompt':'Say hello.','answer':'Hello.'}]
 with torch.no_grad():
  actual=short_logp(t,m,c,requests)
  completions=[completion_tokens(t,r['prompt'],r['answer']) for r in requests];sid,satt=pad(t,[r[0] for r in completions]);logits=m(input_ids=sid,attention_mask=satt,use_cache=False).logits.float();manual=[]
  for i,(seq,st,en) in enumerate(completions):
   offset=sid.shape[1]-len(seq);values=[]
   for position in range(st,en):values.append(logits[i,offset+position-1].log_softmax(-1)[seq[position]])
   manual.append(torch.stack(values).sum())
  expected=torch.stack(manual);assert torch.allclose(actual,expected,atol=1e-6,rtol=0),(actual,expected)
 c.close();pair=Pair(m,1);tc=pair.tc;reference=tc.official_reference();x=captured['x'][:,-4:].contiguous()
 with torch.no_grad():
  z=tc.encode(x);zr=reference.encode(x);y=tc.decode(z);yr=reference.decode(zr);full=tc(x);fullr=reference(x)
 comparisons={}
 for name,a,b in [('encode',z,zr),('decode',y,yr),('forward',full,fullr)]:
  comparisons[name]={'equal':bool(torch.equal(a,b)),'max_absolute_error':float((a.float()-b.float()).abs().max()),'shape':list(a.shape),'dtype':str(a.dtype)}
  assert comparisons[name]['equal'],comparisons
 assert tc.activation_kind=='relu' and reference.W_skip is None and float(z.min())>=0
 # Confirm optimization master gradients flow through native BF16 casts; no parameter update.
 xgrad=x.detach().requires_grad_(True);tc(xgrad).float().square().mean().backward();assert torch.isfinite(xgrad.grad).all() and xgrad.grad.abs().max()>0
 original=pair.original_mlp;pair.install_independent()
 assert pair.original_mlp is None and m.model.layers[SPEC['layer']].mlp is tc
 assert all(module is not original for module in m.modules())
 with torch.no_grad():
  native_logits=m(input_ids=ids,attention_mask=att,use_cache=False).logits
 assert torch.isfinite(native_logits).all()
 with torch.no_grad():
  generated=m.generate(input_ids=ids,attention_mask=att,max_new_tokens=8,do_sample=False,pad_token_id=t.pad_token_id)
 assert generated.shape[1]>ids.shape[1]
 del reference,original
 result={'passed':True,'synthetic_only':True,'official_reference_commit':'255d989e93be1299d53d67b59e9fd76a0e274b14','official_loader_explicit_dtype':'bfloat16','published_checkpoint_dtype':'bfloat16','optimization_master_dtype':'float32','native_activation':tc.activation_kind,'no_threshold_key':True,'no_skip_or_error_addback':True,'x_scale':1,'y_scale':1,'comparisons':comparisons,'completion_score_max_error':float((actual-expected).abs().max()),'zero_dense_control_exact_identity':True,'independent_mlp_replacement':True,'gradient_probe_finite_nonzero':True,'finite_replacement_logits':True,'generation_new_tokens_max':generated.shape[1]-ids.shape[1],'source_code_sha256':{name:sha(Path(__file__).parent/name) for name in ['model.py','transcoder.py','spec.py','fit_controls.py']},'peak_memory_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,'seconds':time.time()-started}
 dump(OUT/'audits/runtime_smoke.json',result);log(result)
if __name__=='__main__':main()
