import contextlib
import torch
from .sae_adapter import SAERunner

class BehaviorTrainingRunner(SAERunner):
    def __init__(self,cfg):
        super().__init__(cfg);self.control=None
    @contextlib.contextmanager
    def intervene(self,config=None,teacher_start=None,gradient=False,active_rows=None):
        if config is None or config.get('mode') not in {'clamp','direction','reconstruct','ablate_trained'}:
            with super().intervene(config,teacher_start,gradient,active_rows) as state:yield state
            return
        state={'calls':0,'events':[],'positions':0,'ablation_positive':0,'penalties':[]}
        def hook(module,inputs,output):
            h=output[0] if isinstance(output,tuple) else output;call=state['calls'];state['calls']+=1
            if config['mode']=='reconstruct':
                changed=self.sae.decode(self.sae.encode(h)) if self.control is None else self.control.reconstruct(h)
                return (changed.to(h.dtype),)+output[1:] if isinstance(output,tuple) else changed.to(h.dtype)
            if 'teacher_mask' in config:
                mask=config['teacher_mask'];start=0;stop=h.shape[1]
            elif call==0:
                start=h.shape[1]-1;stop=h.shape[1];mask=None
            else:start=0;stop=h.shape[1];mask=None
            target=h[:,start:stop]
            active=torch.ones(h.shape[0],dtype=torch.bool,device=h.device) if active_rows is None else active_rows()
            if self.control is None:
                z=self.sae.encode_feature(target,config['feature'])
                delta=config.get('u',1.)*(config['c']-z).unsqueeze(-1)*self.sae.W_dec[config['feature']]
            else:
                z=self.control.target_z(target) if hasattr(self.control,'target_z') else target.new_zeros(target.shape[:-1])
                delta=self.control.delta(target,config['c'],'ablate' if config['mode']=='ablate_trained' else 'clamp',config.get('u',1.))
            effective=active[:,None] if mask is None else mask*active[:,None]
            delta=delta*effective.unsqueeze(-1)
            denom=effective.expand(target.shape[:-1]).sum().clamp_min(1)
            penalty=(delta.square().sum(-1)/target.float().square().sum(-1).clamp_min(1e-8)).sum()/denom
            state['penalties'].append(penalty)
            changed=h.clone();changed[:,start:stop]=target+delta.to(h.dtype)
            norms=delta.detach().norm(dim=-1);positive=((z.detach()>0)*effective).sum(-1)
            state['events'].append({'call':call,'start':start,'stop':stop,'batch':h.shape[0],
                'kind':'prefill' if call==0 else 'decode','active_rows':active.tolist(),
                'delta_norm_mean':float(norms.mean()),'delta_norm_max':float(norms.max()),
                'delta_norm_per_row':norms.mean(-1).tolist(),'ablation_positive_per_row':positive.tolist(),
                'natural_z_mean_per_row':z.detach().float().mean(-1).tolist(),'set_value':config['c'],
                'relative_perturbation_per_row':(delta.detach().square().sum(-1)/target.detach().float().square().sum(-1).clamp_min(1e-8)).mean(-1).tolist(),
                'positive_delta_positions':int(((config['c']-z.detach()>0)*effective).sum()),
                'negative_delta_positions':int(((config['c']-z.detach()<0)*effective).sum())})
            return (changed,)+output[1:] if isinstance(output,tuple) else changed
        handle=self.module.register_forward_hook(hook)
        try:yield state
        finally:handle.remove()

    def batch_forward(self,prompts,suffix_ids,control=None,targets=False):
        pids=[self.tokenizer.encode(p,add_special_tokens=True) for p in prompts]
        seqs=[p+(y[:-1] if targets else y) for p,y in zip(pids,suffix_ids)]
        length=max(map(len,seqs));batch=len(seqs)
        ids=torch.full((batch,length),self.tokenizer.pad_token_id,device=self.device,dtype=torch.long)
        attn=torch.zeros_like(ids);mask=torch.zeros_like(ids,dtype=torch.bool)
        for i,(p,seq) in enumerate(zip(pids,seqs)):
            offset=length-len(seq);ids[i,offset:]=torch.tensor(seq,device=self.device);attn[i,offset:]=1;mask[i,offset+len(p)-1:]=True
        ic=None if control is None else dict(control,teacher_mask=mask)
        keep=max(map(len,suffix_ids)) if targets else 1
        with self.intervene(ic) as state:
            result=self.model(input_ids=ids,attention_mask=attn,use_cache=False,logits_to_keep=keep)
        penalty=torch.stack(state['penalties']).mean() if state.get('penalties') else result.logits.new_zeros(())
        return result.logits,penalty
