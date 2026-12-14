from core import *
from spec import language
setup();t,m,_=base_load('T');pair=Pair(m,1);checks={};c=Controller(m,space='T');ids,att=pad(t,[chat(t,'Explain what photosynthesis is.'),chat(t,'Answer YES.')]);captured=[]
h=pair.layer.mlp.register_forward_pre_hook(lambda mod,args:captured.append(args[0].detach()))
with torch.no_grad():m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1)
h.remove();c.close();x=captured[0];ref=pair.tc.official_reference()
with torch.no_grad():
 native=ref(x if SPEC['family']=='llama' else x.float());native=native[0] if isinstance(native,tuple) else native;actual=pair.tc(x);checks['native_TC_max_abs']=float((actual.float()-native.to(actual.dtype).float()).abs().max());assert checks['native_TC_max_abs']<1e-5
called=[];h=pair.original_mlp.register_forward_hook(lambda *args:called.append(True));pair.install_independent();support=torch.load(OUT/'support.pt',weights_only=True);c=attach(m,pair,'F',support)
with torch.no_grad():
 c.vector=None;off=m(input_ids=ids,attention_mask=att,use_cache=False).logits;c.vector=torch.zeros(len(support),device='cuda');zero=m(input_ids=ids,attention_mask=att,use_cache=False).logits;checks['alpha_zero_exact']=torch.equal(off,zero);assert checks['alpha_zero_exact'];assert not called;checks['replaced_MLP_not_called']=True
 # full-prefix vs tokenwise cache forward at nonzero latent control (BF16 tolerance)
 c.vector=project(c,torch.load(direction_path('F'),weights_only=True)['CAA'].cuda(),binding()['b']);one=ids[0:1,-min(8,ids.shape[1]):];mask=torch.ones_like(one);full=m(input_ids=one,attention_mask=mask,use_cache=False).logits;cache=None;parts=[]
 for i in range(one.shape[1]):
  o=m(input_ids=one[:,i:i+1],attention_mask=mask[:,:i+1],past_key_values=cache,use_cache=True);cache=o.past_key_values;parts.append(o.logits)
 sequential=torch.cat(parts,1);checks['prefill_decode_logits_max_abs']=float((full-sequential).abs().max());checks['prefill_decode_argmax_agreement']=float((full.argmax(-1)==sequential.argmax(-1)).float().mean());assert checks['prefill_decode_logits_max_abs']<1
h.remove();c.close();dump(OUT/'binding_checks.json',checks);log(checks)
