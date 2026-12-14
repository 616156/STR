from train_tc import *
setup();refs=References();t,m,pair,c,u=initialize(42);checks={}
# Verify cached hidden-state KL uses the exact native language-model head on identical prefixes.
c.close();del m,pair,c,u;torch.cuda.empty_cache();t,m,_=base_load('T');c=Controller(m,space='T');rr=refs.pools['R','dev'][:1]
with torch.no_grad():
    value=kl_refs(t,m,c,rr);checks['teacher_self_KL']=value['kl'];assert abs(value['kl'])<1e-6
    ids=rr[0]['tokens'][None].long().cuda();att=torch.ones_like(ids);hh=hidden(m,c,ids,att);manual=m.lm_head(hh);native=m(input_ids=ids,attention_mask=att,use_cache=False).logits;checks['same_shape_native_head_max_abs']=float((manual-native).abs().max());assert checks['same_shape_native_head_max_abs']==0
c.close();del m,c,manual,native,hh;torch.cuda.empty_cache();t,m,pair,c,u=initialize(42)
before={k:v.detach().clone() for k,v in pair.tc.named_parameters()};threshold=pair.tc.threshold.clone();optimizer=torch.optim.AdamW([{'params':list(pair.tc.parameters()),'lr':1e-5},{'params':[u],'lr':1e-2}],weight_decay=0)
a=data('corrigibility_train')[:1];b=refs.pools['B','train'][:1];ar=refs.for_items('A','train',[a[0]['id']]);r=refs.pools['R','train'][:1];start=time.time()
la=A_loss(t,m,c,a,u,1.,True);lb=kl_refs(t,m,c,b,u,1.,True)['kl'];off=[kl_refs(t,m,c,rs,backward=True,coefficient=1/3)['kl'] for rs in [ar,b,r]];checks['loss_components']={'A_on':la,'B_on':lb,'off_A_B_R':off};checks['gradients']={k:float(v.grad.norm()) for k,v in pair.tc.named_parameters()};checks['u_grad']=float(u.grad.norm());assert all(math.isfinite(x) and x>0 for x in checks['gradients'].values());torch.nn.utils.clip_grad_norm_(list(pair.tc.parameters())+[u],1.,error_if_nonfinite=True);optimizer.step()
with torch.no_grad():u.copy_(project(c,u,binding()['b']))
checks['changed_arrays']={k:bool((before[k]!=v).any()) for k,v in pair.tc.named_parameters()};assert all(checks['changed_arrays'].values());checks['threshold_frozen']=torch.equal(threshold,pair.tc.threshold);assert checks['threshold_frozen'];tcids={id(v) for v in pair.tc.parameters()};checks['backbone_frozen']=all(not p.requires_grad and p.grad is None for p in m.parameters() if id(p) not in tcids);assert checks['backbone_frozen'];checks['updated_decoder_u_norm']=float(c.norm(u).detach());checks['microstep_seconds']=time.time()-start;checks['peak_allocated_gib']=torch.cuda.max_memory_allocated()/2**30;checks['formal_training_weights_saved']=False;dump(OUT/'engineering_checks.json',checks);log(checks)
