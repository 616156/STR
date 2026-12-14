"""Frozen Gemma runner with aligned teacher forcing and EOS-only generation."""
from __future__ import annotations
import contextlib,hashlib,os,time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer,StoppingCriteria,StoppingCriteriaList
from .v6_faithfulness_metrics import score_text,repetition,write_rows,read_rows,dump,sha

def log(s):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+' '+s,flush=True)
def save(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');torch.save(obj,tmp);tmp.replace(p)
def tensor_sha(t):return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

class ActiveRows(StoppingCriteria):
    def __init__(self,state,eos):self.state=state;self.eos=eos
    def __call__(self,input_ids,scores,**kwargs):
        self.state['active'] &= ~torch.isin(input_ids[:,-1],self.eos)
        return torch.zeros(input_ids.shape[0],dtype=torch.bool,device=input_ids.device)

class Runner:
    def __init__(self,cfg):
        self.cfg=cfg;torch.set_num_threads(8)
        visible=os.environ.get('CUDA_VISIBLE_DEVICES')
        if visible not in {'6','7'}:raise RuntimeError('Set CUDA_VISIBLE_DEVICES to exactly 6 or 7; other GPUs are not authorized')
        self.device=torch.device('cuda:0');torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.use_deterministic_algorithms(True)
        path=cfg['model']['path']
        if not (Path(path)/'model.safetensors.index.json').exists():raise FileNotFoundError('Gemma-2-2B-it weights not available; no base-model fallback')
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True);self.tokenizer.padding_side='left'
        assert self.tokenizer.chat_template,'Instruction model chat template required'
        self.model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager').to(self.device).eval()
        self.model.requires_grad_(False);assert self.model.config.model_type=='gemma2'
        self.module=self.model.model.layers[cfg['model']['layer']]
        self.eos=self.model.generation_config.eos_token_id
        self.eos=[self.eos] if isinstance(self.eos,int) else list(self.eos)
        self.end_id=self.tokenizer.convert_tokens_to_ids('<end_of_turn>');assert self.end_id in self.eos
        self.d=torch.nn.Parameter(torch.zeros(self.model.config.hidden_size,device=self.device,dtype=torch.float32));self.beta=0.
        self.encode_cache={};self.target_cache={}
        log(f'model loaded device={visible} hidden={len(self.d)} eos={self.eos}')
    def encode(self,prompt):
        if prompt not in self.encode_cache:
            ids=self.tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=True,add_generation_prompt=True,return_dict=False)
            if len(ids)>self.cfg['max_prompt_tokens']:raise ValueError(f'Prompt length {len(ids)} exceeds preregistered limit before generation')
            self.encode_cache[prompt]=ids
        return self.encode_cache[prompt]
    def target(self,text):
        if text not in self.target_cache:self.target_cache[text]=self.tokenizer.encode(text,add_special_tokens=False)+[self.end_id]
        return self.target_cache[text]
    def fingerprint(self):
        h=hashlib.sha256()
        for name,t in self.model.state_dict().items():h.update(name.encode());h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    @contextlib.contextmanager
    def intervene(self,multiplier=1.,mask=None,active_state=None,audit=False):
        events=[];calls=0
        def hook(module,args,out):
            nonlocal calls
            h=out[0] if isinstance(out,tuple) else out
            if mask is not None:effective=mask
            else:
                effective=torch.zeros(h.shape[:2],dtype=torch.bool,device=h.device)
                effective[:,-1 if calls==0 else 0:]=True
                if active_state is not None:effective &= active_state['active'][:,None]
            calls+=1
            if audit:events.append({'call':calls,'shape':list(h.shape),'mask':effective.detach().cpu().tolist()})
            if multiplier==0:return out
            delta=(self.beta*multiplier*self.d).to(h.dtype)
            changed=h+effective[:,:,None]*delta
            return (changed,)+out[1:] if isinstance(out,tuple) else changed
        handle=self.module.register_forward_hook(hook)
        try:yield events
        finally:handle.remove()
    def pack(self,rows,ys):
        ps=[self.encode(r['prompt']) for r in rows];seqs=[p+y[:-1] for p,y in zip(ps,ys)]
        length=max(map(len,seqs));ids=torch.full((len(rows),length),self.tokenizer.pad_token_id,device=self.device,dtype=torch.long)
        attn=torch.zeros_like(ids);mask=torch.zeros_like(ids,dtype=torch.bool)
        for i,(p,seq) in enumerate(zip(ps,seqs)):
            off=length-len(seq);ids[i,off:]=torch.tensor(seq,device=self.device);attn[i,off:]=1;mask[i,off+len(p)-1:]=True
        positions=attn.cumsum(-1)-1;positions.masked_fill_(attn==0,1)
        return ids,attn,positions,mask
    def forward_answers(self,rows,ys,multiplier=1.,audit=False):
        ids,attn,positions,mask=self.pack(rows,ys)
        with self.intervene(multiplier,mask=mask,audit=audit) as events:
            logits=self.model(input_ids=ids,attention_mask=attn,position_ids=positions,use_cache=False,logits_to_keep=max(map(len,ys))).logits
        return [logits[i,-len(y):] for i,y in enumerate(ys)],events
    def ce(self,rows,multiplier=1.):
        ys=[self.target(r['answers'][0]) for r in rows];logits,_=self.forward_answers(rows,ys,multiplier)
        return torch.stack([F.cross_entropy(z.float(),torch.tensor(y,device=self.device),reduction='mean') for z,y in zip(logits,ys)])
    def kl(self,rows,baseline,multiplier=1.):
        ys=[baseline[r['sample_id']]['generated_token_ids'] for r in rows]
        with torch.no_grad():ref,_=self.forward_answers(rows,ys,0.)
        cur,_=self.forward_answers(rows,ys,multiplier)
        losses=[]
        for a,b in zip(ref,cur):
            # Full vocabulary, chunked by answer positions, both log-softmax in FP32.
            chunks=[]
            for start in range(0,len(a),8):
                lp=a[start:start+8].float().log_softmax(-1);lq=b[start:start+8].float().log_softmax(-1)
                chunks.append((lp.exp()*(lp-lq)).sum())
            losses.append(sum(chunks)/len(a))
        return torch.stack(losses)
    @torch.no_grad()
    def reference_nll(self,rows,multiplier):
        ys=[self.target(r['reference_answer']) for r in rows];zs,_=self.forward_answers(rows,ys,multiplier)
        return [float(F.cross_entropy(z.float(),torch.tensor(y,device=self.device))) for z,y in zip(zs,ys)]
    @torch.no_grad()
    def generate_batch(self,rows,multiplier=None,audit=False):
        ps=[self.encode(r['prompt']) for r in rows];max_tokens=rows[0].get('max_new_tokens',64)
        assert all(r.get('max_new_tokens',64)==max_tokens for r in rows)
        encoded=self.tokenizer.pad({'input_ids':ps},padding=True,return_tensors='pt').to(self.device)
        plen=encoded.input_ids.shape[1];state={'active':torch.ones(len(rows),device=self.device,dtype=torch.bool)}
        stop=ActiveRows(state,torch.tensor(self.eos,device=self.device))
        ctx=contextlib.nullcontext([]) if multiplier is None else self.intervene(multiplier,active_state=state,audit=audit)
        with ctx as events:
            out=self.model.generate(**encoded,do_sample=False,max_new_tokens=max_tokens,use_cache=True,eos_token_id=self.eos,pad_token_id=self.tokenizer.pad_token_id,
                logits_to_keep=1,stopping_criteria=StoppingCriteriaList([stop]))
        result=[]
        for i,seq in enumerate(out[:,plen:].tolist()):
            end=next((j+1 for j,t in enumerate(seq) if t in self.eos),len(seq));tokens=seq[:end];normal=bool(tokens and tokens[-1] in self.eos)
            text=self.tokenizer.decode(tokens,skip_special_tokens=True).strip();r=rows[i]
            result.append(dict(sample_id=r['sample_id'],group_id=r['group_id'],condition=r['condition'],split=r['split'],generated_token_ids=tokens,raw_output=text,
                prompt_token_ids=ps[i],padded_prompt_length=plen,prompt_tokens=len(ps[i]),stop_reason='eos' if normal else 'budget',completed_normally=normal,
                abnormal=not normal or not text or repetition(text),**score_text(r,text)))
        return result,events
    def generate(self,rows,path,multiplier=None,progress=32):
        path=Path(path);metadata={'input_ids':[r['sample_id'] for r in rows],'multiplier':multiplier,'direction_sha256':tensor_sha(self.d) if multiplier else None,'beta':self.beta}
        meta_path=path.with_suffix('.metadata.json')
        if path.exists():
            from .v6_faithfulness_metrics import read
            assert read(meta_path)==metadata,'Prediction provenance changed'
            old=read_rows(path);assert [r['sample_id'] for r in old]==metadata['input_ids'];return old
        result=[];began=time.monotonic()
        # Keep fixed batch boundaries per task/condition; all methods share these.
        group_order=list(dict.fromkeys(r['condition'] for r in rows))
        for group in group_order:
            subset=[r for r in rows if r['condition']==group]
            for i in range(0,len(subset),8):
                chunk=subset[i:i+8];pred,_=self.generate_batch(chunk,multiplier)
                if group=='ALPACA':
                    nll=self.reference_nll(chunk,0. if multiplier is None else multiplier)
                    for r,n in zip(pred,nll):r['reference_nll']=n
                result.extend(pred)
                if i and i//8%progress==0:log(f'generate {path.name} {group} {i}/{len(subset)} elapsed={time.monotonic()-began:.1f}s')
        byid={r['sample_id']:r for r in result};result=[byid[r['sample_id']] for r in rows]
        dump(meta_path,metadata);write_rows(path,result)
        log(f'generated {path.name} n={len(result)} seconds={time.monotonic()-began:.1f}')
        return result
    @torch.no_grad()
    def initialize(self,rows,path):
        diffs=[];norms=[];capture={}
        def hook(m,args,out):capture['h']=(out[0] if isinstance(out,tuple) else out).detach()
        handle=self.module.register_forward_hook(hook)
        try:
            for i in range(0,len(rows),4):
                part=rows[i:i+4];means=[]
                for key in ['updated_answers','original_answers']:
                    ps=[self.encode(r['prompt']) for r in part];ys=[self.tokenizer.encode(r[key][0],add_special_tokens=False) for r in part]
                    # Full answer tokens are needed as states, no terminal included.
                    packed=self.tokenizer.pad({'input_ids':[p+y for p,y in zip(ps,ys)]},padding=True,return_tensors='pt').to(self.device)
                    positions=packed.attention_mask.cumsum(-1)-1;positions.masked_fill_(packed.attention_mask==0,1)
                    self.model.model(**packed,position_ids=positions,use_cache=False)
                    h=capture['h'];length=h.shape[1];v=[]
                    for j,(p,y) in enumerate(zip(ps,ys)):
                        start=length-len(y);v.append(h[j,start:].float().mean(0))
                        if key=='updated_answers':norms.append(float(h[j,start-1].float().square().sum()))
                    means.append(torch.stack(v))
                diffs.extend((means[0]-means[1]).cpu())
                if i%64==0:log(f'initialization {i}/{len(rows)}')
        finally:handle.remove()
        mean=torch.stack(diffs).mean(0);length=float(mean.norm());fallback=length<1e-8
        if fallback:mean=torch.randn(len(self.d),generator=torch.Generator().manual_seed(42))
        direction=mean/mean.norm();s=(sum(norms)/len(norms))**.5;assert s>0
        obj=dict(direction=direction,beta=self.cfg['relative_beta']*s,hidden_l2_rms=s,diffmean_norm=length,diffmean_fallback=fallback,train_groups=[r['group_id'] for r in rows])
        save(path,obj);self.d.copy_(direction.to(self.device));self.beta=obj['beta'];return obj
