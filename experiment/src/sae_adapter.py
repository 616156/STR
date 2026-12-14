"""Gemma Scope 1 residual JumpReLU SAE, in original model coordinates.

Official tutorial: https://colab.research.google.com/drive/17dQFYUYnuKnP6OwQPH9v_GSYUW5aj-Rp
Weights already absorb training normalization; no b_dec subtraction in encoder.
"""
from __future__ import annotations
import contextlib
import hashlib
import re
from pathlib import Path
import numpy as np
import torch
from .model import ModelRunner


def file_sha256(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024), b''): h.update(chunk)
    return h.hexdigest()

class GemmaScopeSAE(torch.nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        if cfg['repo'] != 'google/gemma-scope-2b-pt-res': raise ValueError('Only verified Gemma Scope 2B base residual SAE is supported')
        if not re.fullmatch(r'[0-9a-f]{40}', cfg['revision']): raise ValueError('Pin SAE revision; placeholders are forbidden')
        if cfg['normalization'] != 'folded_into_weights' or cfg['decoder_convention'] != 'rows_features': raise ValueError('Unsupported coordinates')
        if f"layer_{cfg['layer']}/" not in cfg['checkpoint']: raise ValueError('Checkpoint layer mismatch')
        if cfg['hook'] != f"model.layers.{cfg['layer']}.output": raise ValueError('Residual post-layer hook required')
        p = Path(cfg['local_path'])
        if not p.is_file(): raise FileNotFoundError(f'Matching SAE unavailable: {p}; no fallback')
        if cfg.get('sha256') and file_sha256(p) != cfg['sha256']: raise ValueError('SAE SHA256 mismatch')
        with np.load(p, allow_pickle=False) as data:
            for key in ['W_enc','W_dec','b_enc','b_dec','threshold']:
                self.register_buffer(key,torch.from_numpy(data[key].copy()).to(device))
        self.width, self.d_model = self.W_dec.shape
        assert self.W_enc.shape == (self.d_model,self.width)
        assert self.width == cfg['width']
        self.eval()
    def encode(self, h):
        pre = h.float() @ self.W_enc + self.b_enc
        return pre.relu() * (pre > self.threshold)
    def encode_feature(self,h,j):
        pre = h.float() @ self.W_enc[:,j] + self.b_enc[j]
        return pre.relu() * (pre > self.threshold[j])
    def decode(self,z): return z @ self.W_dec + self.b_dec
    def delta(self,h,j,alpha,scale,mode='add'):
        if mode=='observe':return torch.zeros_like(h,dtype=torch.float32)
        amplitude = -self.encode_feature(h,j) if mode == 'ablate' else h.new_full(h.shape[:-1],alpha*scale,dtype=torch.float32)
        return amplitude.unsqueeze(-1)*self.W_dec[j]

class SAERunner(ModelRunner):
    def __init__(self,cfg):
        # Parent handles model/tokenizer and legacy generation configuration.
        super().__init__(cfg)
        self.model.requires_grad_(False)
        self.layer = cfg['sae']['layer']; self.sae = GemmaScopeSAE(cfg['sae'],self.device)
        if cfg['model']['name'] != cfg['sae']['training_model'] or self.model.config.model_type != 'gemma2':
            raise ValueError('SAE training model mismatch; transfer is not silently allowed')
        if self.model.config.hidden_size != self.sae.d_model: raise ValueError('SAE hidden size mismatch')
        if cfg['model']['use_chat_template']: raise ValueError('Base model experiment uses raw prompts with BOS')
        self.module = self.layers[self.layer]

    @contextlib.contextmanager
    def intervene(self, config=None, teacher_start=None, gradient=False, active_rows=None):
        state = {'calls':0, 'events':[], 'activations':[], 'ablation_positive':0, 'positions':0}
        def hook(module,inputs,output):
            h = output[0] if isinstance(output,tuple) else output
            call = state['calls']; state['calls'] += 1
            if gradient:
                h = h.detach().requires_grad_(True); state['activations'].append(h)
            if config is not None:
                site = config.get('position','prompt_and_generation')
                if teacher_start is not None:
                    start = teacher_start
                    stop = start+1 if site == 'prompt_only' else h.shape[1]-1
                elif call == 0: start,stop = h.shape[1]-1,h.shape[1]
                elif site == 'prompt_only': start,stop = 0,0
                else: start,stop = 0,h.shape[1]
                if stop > start:
                    target=h[:,start:stop]
                    delta=self.sae.delta(target,config['feature'],config.get('alpha',0),config['scale'],config.get('mode','add'))
                    active=torch.ones(h.shape[0],dtype=torch.bool,device=h.device) if active_rows is None else active_rows()
                    delta=delta*active[:,None,None]
                    positive=torch.zeros(h.shape[0],device=h.device,dtype=torch.long)
                    if config.get('mode') in {'ablate','observe'}:
                        positive=(self.sae.encode_feature(target,config['feature'])>0).sum(-1)*active
                        state['ablation_positive'] += int(positive.sum())
                    state['positions'] += int(active.sum())*target.shape[1]
                    h=h.clone(); h[:,start:stop]=target+delta.to(h.dtype)
                    norms=delta.norm(dim=-1)
                    state['events'].append({'call':call,'start':start,'stop':stop,'batch':h.shape[0],
                        'delta_norm_mean':float(norms.mean()),'delta_norm_max':float(norms.max()),
                        'kind':'prefill' if call==0 else 'decode','active_rows':active.tolist(),
                        'delta_norm_per_row':norms.mean(-1).tolist(),'ablation_positive_per_row':positive.tolist()})
            if isinstance(output,tuple): return (h,)+output[1:]
            return h
        handle=self.module.register_forward_hook(hook)
        try: yield state
        finally: handle.remove()

    def generate_records(self,prompts,config=None):
        if self.cfg.get('protocol_version') in {'answer_boundary_v1','answer_line_v2'}:
            from .stop_protocol import generate_boundary_records
            return generate_boundary_records(self,prompts,config)
        encoded=self.tokenizer(prompts,return_tensors='pt',padding=True).to(self.device)
        plen=encoded.input_ids.shape[1]
        with torch.inference_mode(), self.intervene(config) as state:
            ids=self.model.generate(**encoded, do_sample=False, max_new_tokens=self.cfg['generation']['max_new_tokens'],
                use_cache=True, pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id,
                logits_to_keep=1)
        rows=[]
        for i,seq in enumerate(ids[:,plen:].tolist()):
            eos=self.tokenizer.eos_token_id
            finished=eos in seq; length=seq.index(eos)+1 if finished else len(seq)
            output=seq[:length]
            # Actual hooks also execute on finished rows until batch completion; record both.
            events=[dict(e, batch_row=i) for e in state['events']]
            rows.append({'raw_output':self.tokenizer.decode(output,skip_special_tokens=True),
                         'generated_tokens':length,'truncated':not finished and length>=self.cfg['generation']['max_new_tokens'],
                         'prompt_tokens':int(encoded.attention_mask[i].sum()),'padded_prompt_length':plen,
                         'intervention_events':events,'intervention_count':sum(e['stop']-e['start'] for e in events),
                         'ablation_positive_positions_batch':state['ablation_positive'],
                         'ablation_positions_batch':state['positions']})
        return rows

    def capture(self,prompt,last_n=32):
        encoded=self.tokenizer(prompt,return_tensors='pt').to(self.device); box=[]
        def hook(m,i,o): box.append((o[0] if isinstance(o,tuple) else o)[:,-last_n:].detach().float())
        handle=self.module.register_forward_hook(hook)
        try:
            with torch.inference_mode(): self.model(**encoded,logits_to_keep=1)
        finally: handle.remove()
        return box[0][0]

    def completion_score(self,prompt,completion,config=None,gradient=False):
        p=self.tokenizer.encode(prompt,add_special_tokens=True)
        y=self.tokenizer.encode(completion,add_special_tokens=False)
        ids=torch.tensor([p+y],device=self.device)
        with torch.set_grad_enabled(gradient), self.intervene(config,teacher_start=len(p)-1,gradient=gradient) as state:
            # Keep exactly shifted completion-predicting logits; final token's prediction is not used.
            out=self.model(input_ids=ids,use_cache=False,logits_to_keep=len(y)+1)
            logp=out.logits[0,:-1].float().log_softmax(-1)
            score=logp[torch.arange(len(y),device=self.device),torch.tensor(y,device=self.device)].mean()
            g=None
            if gradient:
                act=state['activations'][0]
                g=torch.autograd.grad(score,act)[0][0,len(p)-1:-1].sum(0).detach()
        return float(score.detach()),g,len(y)

    def weight_fingerprint(self):
        h=hashlib.sha256()
        # Exact full tensor hash, CPU chunks, before and after the scan.
        for name,t in list(self.model.state_dict().items())+list(self.sae.state_dict().items()):
            h.update(name.encode()); h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
