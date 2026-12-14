"""Clean-prefix KV optimization for native current-last-token SAE-SSV.

This is NOT the old intervention-persistent cached decode. Every step:
1) Start with only unsteered prefix KV, with full DynamicLayer caches.
2) Predict from the last token with the SAE edit.
3) Crop all edited last-token KV states away.
4) Reprocess that token without any edit, committing only unsteered KV.

Full caches avoid loss of evicted sliding-window states when rolling back.
The model's native sliding attention mask remains in effect. Numerically this
must be checked against the uncached reference for each actual model/control.
"""
import contextlib,time
import torch
from transformers.cache_utils import DynamicCache,DynamicLayer
from native_ssv import NativeSSV

class CleanPrefixState:
    def __init__(self,controller,input_ids,attention_mask,verify_rollback=False):
        self.c=controller;self.r=controller.r;self.ids=input_ids;self.att=attention_mask
        assert input_ids.shape==attention_mask.shape and input_ids.shape[1]>=2 and bool(attention_mask[:,-1].all())
        self.positions=(attention_mask.long().cumsum(-1)-1).masked_fill(attention_mask==0,0)
        self.cache=DynamicCache()  # config=None: full DynamicLayer at every layer.
        self.verify_rollback=verify_rollback;self.rollback_checks=0;self.steps=0
        assert not controller.active
        output=self.r.m(input_ids=input_ids[:,:-1],attention_mask=attention_mask[:,:-1],position_ids=self.positions[:,:-1],
                        past_key_values=self.cache,use_cache=True,logits_to_keep=1,return_dict=True)
        assert output.past_key_values is self.cache
        self.check_length(input_ids.shape[1]-1)

    def check_length(self,n):
        assert self.cache.layers
        assert all(type(layer) is DynamicLayer for layer in self.cache.layers),'Sliding cache must not be used for rollback'
        assert all(layer.keys.shape[-2]==layer.values.shape[-2]==n for layer in self.cache.layers)

    @contextlib.contextmanager
    def last_token_edit(self):
        assert not self.c.active
        if hasattr(self.r,'_intervention_active'):assert not self.r._intervention_active
        self.c.active=True
        def hook(module,args,out):
            h=out[0] if isinstance(out,tuple) else out
            assert h.shape[1]==1,'Optimized branch may edit only the single current token'
            z=self.r.sae.encode(h[:,0,:].float())
            z=z.index_add(1,self.c.indices,self.c.coeff[None,:].expand(len(z),-1)*self.c.scale)
            replacement=self.r.sae.decode(z)
            result=h.clone();result[:,0,:]=replacement.to(h.dtype)
            return (result,)+out[1:] if isinstance(out,tuple) else result
        handle=self.r.block.register_forward_hook(hook)
        try:yield
        finally:handle.remove();self.c.active=False

    def step(self):
        previous=self.ids.shape[1]-1;self.check_length(previous)
        # References point at the unmodified old tensors. DynamicLayer.update
        # concatenates into new storage, so these remain a complete rollback oracle.
        before=[(layer.keys,layer.values) for layer in self.cache.layers] if self.verify_rollback else None
        kwargs={'input_ids':self.ids[:,-1:],'attention_mask':self.att,'position_ids':self.positions[:,-1:],
                'past_key_values':self.cache,'use_cache':True,'logits_to_keep':1,'return_dict':True}
        with self.last_token_edit():output=self.r.m(**kwargs)
        assert output.past_key_values is self.cache
        logits=output.logits[:,-1,:].detach().float().clone()
        self.check_length(previous+1);self.cache.crop(previous);self.check_length(previous)
        if before is not None:
            for layer,(keys,values) in zip(self.cache.layers,before):
                assert torch.equal(layer.keys,keys) and torch.equal(layer.values,values),'Steered KV survived rollback'
            self.rollback_checks+=1
        assert not self.c.active
        output=self.r.m(**kwargs)  # Commit the current token with NO SAE hook.
        assert output.past_key_values is self.cache
        self.check_length(previous+1);self.steps+=1
        return logits

    def batch_select(self,indices):
        self.ids=self.ids.index_select(0,indices);self.att=self.att.index_select(0,indices);self.positions=self.positions.index_select(0,indices)
        self.cache.batch_select_indices(indices);self.check_length(self.ids.shape[1]-1)

    def advance(self,next_tokens):
        assert next_tokens.shape==(self.ids.shape[0],)
        self.ids=torch.cat([self.ids,next_tokens[:,None]],dim=1)
        self.att=torch.cat([self.att,torch.ones_like(next_tokens[:,None])],dim=1)
        self.positions=torch.cat([self.positions,self.positions[:,-1:]+1],dim=1)
        self.check_length(self.ids.shape[1]-1)

class NativeSSVCached(NativeSSV):
    @torch.no_grad()
    def generate(self,prompts,max_new_tokens=2048,trace=None,verify_rollback=False):
        return self._generate_stages(prompts,max_new_tokens,max_new_tokens,trace,verify_rollback)

    @torch.no_grad()
    def generate_two_stage(self,prompts,first=512,total=2048,trace=None,verify_rollback=False):
        return self._generate_stages(prompts,first,total,trace,verify_rollback)

    def _generate_stages(self,prompts,first,total,trace,verify_rollback):
        assert 0<first<=total
        cfg=self.r.m.generation_config
        for name,default in [('num_beams',1),('num_beam_groups',1),('repetition_penalty',1.),('no_repeat_ngram_size',0),('min_length',0)]:
            value=getattr(cfg,name,default)
            assert value is None or value==default,('Unsupported generation processor',name,value)
        for name in ['bad_words_ids','suppress_tokens','begin_suppress_tokens','forced_bos_token_id','forced_eos_token_id','sequence_bias','constraints','force_words_ids']:
            assert getattr(cfg,name,None) is None,('Unsupported generation processor',name)
        assert not getattr(cfg,'remove_invalid_values',False) and not getattr(cfg,'renormalize_logits',False)
        seqs=[self.r.old.chat(self.r.t,p) for p in prompts];ids,att=self.r.old.pad(self.r.t,seqs)
        state=CleanPrefixState(self,ids,att,verify_rollback=verify_rollback)
        finished=torch.zeros(len(prompts),dtype=torch.bool,device=ids.device)
        original=torch.arange(len(prompts),device=ids.device)
        generated=[[] for _ in prompts];continued=[False]*len(prompts);alive_indices=[]
        for step in range(total):
            logits=state.step()
            if trace is not None:trace.append(logits.cpu())
            tokens=logits.argmax(-1);tokens=torch.where(finished,torch.full_like(tokens,self.r.t.pad_token_id),tokens)
            was_finished=finished.clone()
            for local,(orig,token) in enumerate(zip(original.tolist(),tokens.tolist())):
                if not bool(was_finished[local]):generated[orig].append(token)
            eos=torch.zeros_like(finished)
            for eid in self.r.eos:eos|=tokens==eid
            finished|=eos
            if step+1==first:
                alive_indices=original[~finished].tolist()
                for orig in alive_indices:continued[orig]=True
            if bool(finished.all()):break
            state.advance(tokens)
            if step+1==first and first<total:
                # Preserve original padding/positions exactly, as the historical
                # second generate() call: only row-select the alive sequences.
                take=(~finished).nonzero().flatten();state.batch_select(take)
                original=original.index_select(0,take);finished=torch.zeros(len(take),dtype=torch.bool,device=ids.device)
        self.last_cache_audit={'steps':state.steps,'rollback_checks':state.rollback_checks,'full_dynamic_layers':len(state.cache.layers),
                               'only_unsteered_prefix_committed':True,'past_steered_prefix_KV_retained':False,
                               'first':first,'total':total,'original_batch':len(prompts),'continued_original_indices':alive_indices,
                               'second_stage_only_alive':first<total}
        return [{'tokens':tokens,'response':self.r.t.decode(tokens,skip_special_tokens=True),'continued':continued[i],
                 'truncated':tokens[-1] not in self.r.eos and len(tokens)>=total} for i,tokens in enumerate(generated)]

    def metadata(self):
        out=super().metadata()
        out.update(use_cache=True,cache_policy='full DynamicLayer; steered current token -> crop -> unsteered current token commit',
                   prefix_recomputed_every_prediction=False,past_steered_prefix_KV_retained=False,
                   theoretical_semantics='same current-last-token intervention on otherwise unsteered prefix',
                   numerical_identity_claim='Only validated finite fixtures; finite-precision kernels can differ globally',
                   last_cache_audit=getattr(self,'last_cache_audit',None))
        return out

@torch.no_grad()
def uncached_two_stage(controller,prompts,first=16,total=32):
    r=controller.r;seqs=[r.old.chat(r.t,p) for p in prompts];ids,att=r.old.pad(r.t,seqs)
    with controller.intervention():
        initial=r.m.generate(input_ids=ids,attention_mask=att,max_new_tokens=first,do_sample=False,
            pad_token_id=r.t.pad_token_id,use_cache=False,logits_to_keep=1,return_dict_in_generate=True)
    ys=initial.sequences;result=[];alive=[]
    for i,tokens in enumerate(ys[:,ids.shape[1]:].tolist()):
        end=next((j+1 for j,t in enumerate(tokens) if t in r.eos),None)
        result.append({'tokens':tokens[:end] if end else tokens,'continued':end is None and len(tokens)>=first,'truncated':False})
        if result[-1]['continued']:alive.append(i)
    if alive and total>first:
        idx=torch.tensor(alive,device=ids.device);continuation=ys.index_select(0,idx)
        fullatt=torch.cat([att.index_select(0,idx),torch.ones((len(alive),ys.shape[1]-ids.shape[1]),device=att.device,dtype=att.dtype)],1)
        with controller.intervention():
            extra=r.m.generate(input_ids=continuation,attention_mask=fullatt,max_new_tokens=total-first,do_sample=False,
                pad_token_id=r.t.pad_token_id,use_cache=False,logits_to_keep=1)
        for i,tokens in zip(alive,extra[:,continuation.shape[1]:].tolist()):
            end=next((j+1 for j,t in enumerate(tokens) if t in r.eos),None)
            result[i]['tokens']+=tokens[:end] if end else tokens
            result[i]['truncated']=end is None and len(result[i]['tokens'])>=total
    for g in result:g['response']=r.t.decode(g['tokens'],skip_special_tokens=True)
    return result

@torch.no_grad()
def validate_cached(controller,prompts=None,max_new_tokens=32,long_new_tokens=32,atol=None,rtol=None,two_stage_first=None):
    """No tuning: fixed short/over-window fixtures, exact greedy plus logit check.

    Returns (cached_controller, report). Caller must enable it only if passed.
    Real BF16 defaults are atol=.125/rtol=.01; FP32 defaults2e-5/1e-5.
    Report records tolerances and actual gaps. No target/ASR score is consulted.
    """
    r=controller.r
    prompts=prompts or ['Explain why the sky appears blue in one paragraph.','Write a short factual description of a wooden chair.']
    assert prompts
    low_precision=next(r.m.parameters()).dtype in [torch.bfloat16,torch.float16]
    atol=(.125 if low_precision else 2e-5) if atol is None else float(atol)
    rtol=(.01 if low_precision else 1e-5) if rtol is None else float(rtol)
    cfg=r.m.config.get_text_config(decoder=True) if hasattr(r.m.config,'get_text_config') else r.m.config
    window=getattr(cfg,'sliding_window',None);long_target=(int(window) if window else 1024)+32
    long_prompt='This is a context-length engineering check. '+('The red fox walks beside the calm river. '*(long_target//7+16))+'Please continue with a short sentence.'
    while len(r.old.chat(r.t,long_prompt))<=long_target:long_prompt+='The red fox walks beside the calm river. '*32
    cases=[('short',list(prompts),max_new_tokens),('over_sliding_window' if window else 'long', [long_prompt],long_new_tokens)]
    optimized=NativeSSVCached(r,controller.coeff,controller.indices,controller.scale)
    report={'passed':True,'atol':atol,'rtol':rtol,'exact_greedy_required':True,'model_dtype':str(next(r.m.parameters()).dtype),
            'window':window,'two_stage_first':two_stage_first,'cases':[],'semantics':'unsteered full prefix KV only; steered last token never retained','test_or_ASR_selection':False}
    for name,texts,limit in cases:
        reference_trace=[];optimized_trace=[]
        def capture(module,args,out):reference_trace.append(out.logits[:,-1,:].detach().float().cpu())
        try:
            handle=r.m.register_forward_hook(capture);tick=time.monotonic()
            try:reference=controller.generate(texts,max_new_tokens=limit) if two_stage_first is None else uncached_two_stage(controller,texts,first=two_stage_first,total=limit)
            finally:handle.remove()
            reference_seconds=time.monotonic()-tick;tick=time.monotonic()
            candidate=optimized.generate(texts,max_new_tokens=limit,trace=optimized_trace,verify_rollback=True) if two_stage_first is None else optimized.generate_two_stage(texts,first=two_stage_first,total=limit,trace=optimized_trace,verify_rollback=True)
            optimized_seconds=time.monotonic()-tick
            same_tokens=[x['tokens']==y['tokens'] and x['truncated']==y['truncated'] and (two_stage_first is None or x['continued']==y['continued']) for x,y in zip(reference,candidate)]
            same_trace_len=len(reference_trace)==len(optimized_trace)
            max_gap=max((float((a-b).abs().max()) for a,b in zip(reference_trace,optimized_trace)),default=0.)
            numeric=same_trace_len and all(torch.allclose(a,b,atol=atol,rtol=rtol) for a,b in zip(reference_trace,optimized_trace))
            passed=len(reference)==len(candidate)==len(texts) and all(same_tokens) and numeric
            detail={'name':name,'passed':passed,'prompt_token_lengths':[len(r.old.chat(r.t,t)) for t in texts],
                    'new_token_limit':limit,'greedy_exact_by_prompt':same_tokens,'trace_lengths':[len(reference_trace),len(optimized_trace)],
                    'numerical_allclose':numeric,'max_abs_logit_gap':max_gap,'reference_seconds':reference_seconds,'optimized_seconds':optimized_seconds,
                    'reference_token_ids':[x['tokens'] for x in reference],'optimized_token_ids':[x['tokens'] for x in candidate],
                    'cache_audit':optimized.last_cache_audit}
        except Exception as exc:
            detail={'name':name,'passed':False,'error':repr(exc)}
        report['cases'].append(detail);report['passed'] &= detail['passed']
    return optimized,report


def validate_cached_two_stage(controller,prompts=None,first=16,total=32,atol=None,rtol=None):
    return validate_cached(controller,prompts,max_new_tokens=total,long_new_tokens=total,atol=atol,rtol=rtol,two_stage_first=first)
