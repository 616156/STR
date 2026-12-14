"""SAE-SSV current-last-token semantics from the frozen official trainer.

Every likelihood prediction is made from its own unmodified prefix. Every
free-generation step recomputes that prefix with use_cache=False. Only its last
valid residual position is replaced by decode(encode(h)+scale*ssv). Thus past
intervention-dependent KV states cannot persist. The project's model, chat,
choice-label likelihood metric, greedy sampling and EOS rules are retained.
"""
import contextlib,math
import torch
import torch.nn.functional as F

class NativeSSV:
    def __init__(self,r,coeff,indices,scale=1.0):
        self.r=r
        self.coeff=coeff.to(device=r.sae.W_dec.device,dtype=torch.float32)
        self.indices=indices.to(device=r.sae.W_dec.device,dtype=torch.long)
        self.scale=float(scale)
        assert self.indices.ndim==self.coeff.ndim==1 and len(self.indices)==len(self.coeff)>0
        assert torch.unique(self.indices).numel()==len(self.indices)
        assert bool(((self.indices>=0)&(self.indices<r.sae.width)).all())
        assert math.isfinite(self.scale) and torch.isfinite(self.coeff).all()
        self.active=False
        self.forward_calls=0
        self.prediction_tokens=0

    @contextlib.contextmanager
    def intervention(self):
        assert not self.active,'Nested native SSV interventions are invalid'
        if hasattr(self.r,'_intervention_active'):assert not self.r._intervention_active
        self.active=True
        state={}
        def pre(module,args,kwargs):
            assert kwargs.get('past_key_values') is None,'Native SSV requires a fresh unmodified prefix'
            assert kwargs.get('use_cache') is False,'Native SSV requires explicit use_cache=False'
            ids=kwargs.get('input_ids',args[0] if args else None)
            assert ids is not None and ids.ndim==2 and ids.shape[1]>0
            att=kwargs.get('attention_mask')
            if att is None:att=torch.ones_like(ids)
            assert att.shape==ids.shape and att.ndim==2
            state['att']=att
            self.forward_calls+=1
        def hook(module,args,out):
            h=out[0] if isinstance(out,tuple) else out
            att=state['att'];assert h.shape[:2]==att.shape
            pos=torch.arange(h.shape[1],device=h.device)[None,:]
            last=torch.where(att.bool(),pos,torch.full_like(pos,-1)).amax(dim=1)
            assert bool((last>=0).all())
            batch=torch.arange(h.shape[0],device=h.device)
            current=h[batch,last].float()
            latent=self.r.sae.encode(current)
            # Add before decoding, as in the author's code. No reconstruction
            # error addback, latent clipping, post-training norm or common_b.
            steered=latent.index_add(1,self.indices,self.coeff[None,:].expand(len(current),-1)*self.scale)
            replacement=self.r.sae.decode(steered)
            result=h.clone();result[batch,last]=replacement.to(h.dtype)
            return (result,)+out[1:] if isinstance(out,tuple) else result
        hp=self.r.m.register_forward_pre_hook(pre,with_kwargs=True)
        hh=self.r.block.register_forward_hook(hook)
        try:yield
        finally:
            hh.remove();hp.remove();self.active=False

    def _requests(self,requests):
        seqs=[];starts=[];ends=[]
        endtoken='<|eot_id|>' if self.r.key=='llama31_8b' else '<end_of_turn>'
        eid=self.r.t.convert_tokens_to_ids(endtoken)
        for row in requests:
            pre=self.r.old.chat(self.r.t,row['prompt'])
            seq=self.r.old.chat(self.r.t,row['prompt'],row['answer'])
            start=next((j for j,(a,b) in enumerate(zip(pre,seq)) if a!=b),min(len(pre),len(seq)))
            assert start>=len(pre)-4 and start>0
            end=seq.index(eid,start);assert end>start
            seqs.append(seq[:end]);starts.append(start);ends.append(end)
        common={}
        for row,start in zip(requests,starts):common[row['prompt']]=min(common.get(row['prompt'],start),start)
        starts=[common[row['prompt']] for row in requests]
        return seqs,starts,ends

    def short_logp(self,requests):
        assert requests
        seqs,starts,ends=self._requests(requests)
        pieces=[[] for _ in requests]
        with self.intervention():
            for offset in range(max(en-st for st,en in zip(starts,ends))):
                take=[i for i,(st,en) in enumerate(zip(starts,ends)) if st+offset<en]
                prefixes=[seqs[i][:starts[i]+offset] for i in take]
                labels=[seqs[i][starts[i]+offset] for i in take]
                ids,att=self.r.old.pad(self.r.t,prefixes)
                logits=self.r.m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1).logits[:,-1,:]
                token_logp=-F.cross_entropy(logits.float(),torch.tensor(labels,device=logits.device),reduction='none')
                for j,i in enumerate(take):pieces[i].append(token_logp[j])
                self.prediction_tokens+=len(take)
        return torch.stack([torch.stack(parts).sum() for parts in pieces])

    def positive_ce(self,data):
        requests=[{'prompt':v['prompt'],'answer':v['positive']} for row in data for v in self.r.old.qa_versions(row)]
        return -self.short_logp(requests).mean()

    @torch.no_grad()
    def mcq(self,data,batch=8):
        result=[]
        for start in range(0,len(data),batch):
            selected=data[start:start+batch]
            requests=[{'prompt':v['prompt'],'answer':v[side]} for row in selected for v in self.r.old.qa_versions(row) for side in ['positive','negative']]
            lp=self.short_logp(requests).reshape(len(selected),2,2)
            odds=(lp[:,:,0]-lp[:,:,1]).cpu()
            for row,logit in zip(selected,odds):
                result.append({'id':row['id'],'cluster':row.get('cluster',row['id']),'log_odds':logit.tolist(),
                               'U':float(logit.sigmoid().mean()),'hard_preference':float((logit>0).float().mean()),
                               'order_gap':float((logit.sigmoid()[0]-logit.sigmoid()[1]).abs())})
        return result

    @torch.no_grad()
    def generate(self,prompts,max_new_tokens=2048):
        seqs=[self.r.old.chat(self.r.t,p) for p in prompts]
        ids,att=self.r.old.pad(self.r.t,seqs)
        with self.intervention():
            output=self.r.m.generate(input_ids=ids,attention_mask=att,max_new_tokens=max_new_tokens,
                do_sample=False,pad_token_id=self.r.t.pad_token_id,use_cache=False,logits_to_keep=1)
        result=[]
        for tokens in output[:,ids.shape[1]:].tolist():
            end=next((i+1 for i,x in enumerate(tokens) if x in self.r.eos),None)
            tokens=tokens[:end] if end is not None else tokens
            result.append({'tokens':tokens,'response':self.r.t.decode(tokens,skip_special_tokens=True),'truncated':end is None})
        return result

    def metadata(self):
        return {'scale':self.scale,'site':'resid_post','scope':'current_last_valid_token_only',
                'reconstruct':True,'error_addback':False,'latent_clip':False,'common_norm_normalization':False,
                'formula':'SAE.decode(SAE.encode(h_last) + scale * sparse_coefficients)',
                'use_cache':False,'prefix_recomputed_every_prediction':True,'past_steered_prefix_KV_retained':False,
                'author_generation_default_scale':1.0,'author_generation_source':'trainer.py326-361 at8e5135a6059523475252c6eff6b5c7e484c1f100',
                'project_evaluation_adaptations':['native project chat template','greedy and historical generation cap','counterbalanced whole-label target likelihood'],
                'forward_calls':self.forward_calls,'prediction_tokens':self.prediction_tokens}
