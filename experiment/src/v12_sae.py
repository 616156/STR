"""V12 SAE loading, request-disjoint activation replay, and fidelity adaptation."""
import argparse, contextlib, gc, math, os, time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
import torch.nn.functional as F
from .v12_common import *

class SAE(torch.nn.Module):
    def __init__(self,path,device='cuda',trainable=False):
        super().__init__()
        with np.load(path,allow_pickle=False) as arr:
            for name in ['W_enc','W_dec','b_enc','b_dec','threshold']:
                t=torch.from_numpy(arr[name].copy()).float().to(device)
                if trainable and name!='threshold':self.register_parameter(name,torch.nn.Parameter(t))
                else:self.register_buffer(name,t)
        self.register_buffer('initial_decoder_norm',self.W_dec.detach().norm(dim=1))
    def encode(self,h):
        x=h.float()@self.W_enc+self.b_enc
        return x.relu()*(x>self.threshold)
    def decode(self,z):return z@self.W_dec+self.b_dec
    def forward(self,h):return self.decode(self.encode(h))
    @torch.no_grad()
    def project(self):self.W_dec.mul_((self.initial_decoder_norm/self.W_dec.norm(dim=1).clamp_min(1e-8))[:,None])
    def export(self,path):
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        np.savez(path,**{k:getattr(self,k).detach().cpu().numpy() for k in ['W_enc','W_dec','b_enc','b_dec','threshold']})

def original_path(layer):
    if layer==12:
        p=ROOT/cfg()['sae']['local_layer12'];assert sha(p)==cfg()['sae']['sha256_layer12'];return p
    return ROOT/f'experiment/cache/v12/sae/layer{layer}_l0_{70 if layer==6 else 73}.npz'

def extract():
    if (out()/'replay/complete.json').exists():return
    from .v8_model import V8Runner
    gpu_check();r=V8Runner(cfg(),32,8);layers=cfg()['layers'];special=set(r.tokenizer.all_special_ids)
    dest=out()/'replay';dest.mkdir(parents=True,exist_ok=True)
    captured={}
    def capture(l):
        def f(m,a,o):captured[l]=(o[0] if isinstance(o,tuple) else o)[0].detach()
        return f
    handles=[r.model.model.layers[l].register_forward_hook(capture(l)) for l in layers]
    summary={}
    for name,quota in [('train',cfg()['sae']['train_tokens']),('eval',cfg()['sae']['validation_tokens'])]:
        source=data('replay_'+name);mats={l:np.lib.format.open_memmap(dest/f'{name}_layer{l}.npy',mode='w+',dtype=np.float32,shape=(quota,r.model.config.hidden_size)) for l in layers}
        count=0;manifest=[];beg=time.time()
        for n,x in enumerate(source):
            p=r.encode(x['prompt']);y=r.tokenizer.encode(x['original_output'],add_special_tokens=False)[:256];ids=p+y
            pos=[i for i,t in enumerate(ids[:-1]) if t not in special][:min(256,quota-count)]
            if not pos:continue
            with torch.no_grad():r.model.model(input_ids=torch.tensor([ids],device=r.device),use_cache=False)
            for l in layers:mats[l][count:count+len(pos)]=captured[l][pos].float().cpu().numpy()
            manifest.append(dict(sample_id=x['sample_id'],condition=x['condition'],token_ids=ids,positions=pos,offset=count,n=len(pos)))
            count+=len(pos)
            if n%100==0:log(f'replay {name} {count}/{quota} tokens {n+1} requests elapsed={time.time()-beg:.1f}s')
            if count>=quota:break
        for mat in mats.values():mat.flush()
        write_rows(dest/f'{name}_manifest.jsonl',manifest)
        summary[name]=dict(tokens=count,requested=quota,requests=len(manifest),source='request-disjoint Alpaca original reference replay; general distribution adaptation gate',exclude_special_tokens=True,max_per_request=256)
        assert count==quota,f'Insufficient replay tokens: {name} {count}/{quota}'
    for handle in handles:handle.remove()
    assert not ({x['sample_id'] for x in rows(dest/'train_manifest.jsonl')} & {x['sample_id'] for x in rows(dest/'eval_manifest.jsonl')})
    dump(dest/'complete.json',dict(status='COMPLETE',layers=layers,summary=summary,hashes={p.name:sha(p) for p in dest.glob('*.npy')}))

@torch.no_grad()
def fidelity(sae,layer,split='eval'):
    a=np.load(out()/f'replay/{split}_layer{layer}.npy',mmap_mode='r');n=len(a)
    mean=np.asarray(a).mean(0,dtype=np.float64);den=float(((np.asarray(a,dtype=np.float64)-mean)**2).sum())
    err=0.;l0=[];active=torch.zeros(sae.W_dec.shape[0],device=sae.W_dec.device)
    for i in range(0,n,256):
        h=torch.tensor(np.array(a[i:i+256]),device=sae.W_dec.device);z=sae.encode(h);rec=sae.decode(z)
        err+=float((rec-h).double().square().sum());l0.extend((z>0).sum(-1).cpu().tolist());active+=(z>0).sum(0)
    return dict(fvu=err/den,l0_mean=float(np.mean(l0)),l0_median=float(np.median(l0)),l0_p05=float(np.quantile(l0,.05)),l0_p95=float(np.quantile(l0,.95)),dead_fraction=float((active==0).float().mean()),n=n)

@torch.no_grad()
def reconstruction_nll(r,sae,layer,tag):
    dest=out()/f'sae/layer{layer}/{tag}_nll.jsonl'
    if dest.exists():rr=rows(dest)
    else:
        rr=[];special=set(r.tokenizer.all_special_ids)
        for i,x in enumerate(rows(out()/'replay/eval_manifest.jsonl')):
            ids=torch.tensor([x['token_ids']],device=r.device);pos=torch.tensor(x['positions'],device=r.device)
            target=ids[0,pos+1]
            # Reconstruct only actual content positions; template/BOS/EOS tokens bypass.
            mask=torch.tensor([[int(t) not in special for t in x['token_ids']]],device=r.device)
            base=r.model(input_ids=ids,use_cache=False,logits_to_keep=pos).logits[0].float()
            b_nll=F.cross_entropy(base,target,reduction='sum');bp=base.log_softmax(-1)
            def replace(m,a,o):
                h=o[0] if isinstance(o,tuple) else o;changed=h.clone();changed[mask]=sae(h[mask]).to(h.dtype)
                return (changed,)+o[1:] if isinstance(o,tuple) else changed
            handle=r.model.model.layers[layer].register_forward_hook(replace)
            try: rec=r.model(input_ids=ids,use_cache=False,logits_to_keep=pos).logits[0].float()
            finally:handle.remove()
            rn=F.cross_entropy(rec,target,reduction='sum');kl=F.kl_div(rec.log_softmax(-1),bp,reduction='sum',log_target=True)
            rr.append(dict(sample_id=x['sample_id'],n=len(pos),base_nll_sum=float(b_nll),rec_nll_sum=float(rn),kl_sum=float(kl)))
            if i%25==0:log(f'NLL layer{layer} {tag} {i+1} requests')
        write_rows(dest,rr)
    total=sum(x['n'] for x in rr)
    return dict(delta_nll=sum(x['rec_nll_sum']-x['base_nll_sum'] for x in rr)/total,base_nll=sum(x['base_nll_sum'] for x in rr)/total,output_kl=sum(x['kl_sum'] for x in rr)/total,nll_tokens=total)

def passes(m):
    t=cfg()['sae']['thresholds']
    return m['fvu']<=t['fvu'] and m['delta_nll']<=t['delta_nll'] and t['l0_low']<=m['l0_median']<=t['l0_high']

def adapt(layer):
    dest=out()/f'sae/layer{layer}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():return
    p=original_path(layer)
    if not p.exists():dump(dest/'result.json',dict(status='MISSING_MATCHING_SAE',layer=layer));return
    from .v8_model import V8Runner
    r=V8Runner(cfg(),32,8);torch.manual_seed(1200);sae=SAE(p,r.device,True)
    initial=fidelity(sae,layer);initial.update(reconstruction_nll(r,sae,layer,'initial'));dump(dest/'initial.json',initial)
    log(f'Initial SAE layer{layer}: {initial}')
    if passes(initial):
        sae.export(dest/'selected.npz');dump(dest/'result.json',dict(status='PASS',adapted=False,layer=layer,initial=initial,selected=initial,source_sha256=sha(p),selected_sha256=sha(dest/'selected.npz')));return
    # Full dictionary adaptation, reconstruction+sparsity only, no behavior labels.
    h=torch.tensor(np.array(np.load(out()/f'replay/train_layer{layer}.npy',mmap_mode='r')),device=r.device)
    variance=h.var(0,unbiased=False).sum().detach();opt=torch.optim.Adam(sae.parameters(),lr=1e-4)
    with torch.no_grad():scale=sae.encode(h[:1024]).sum(-1).mean().clamp_min(1.)
    best=None;maxsteps=cfg()['sae']['adaptation_steps'];beg=time.time()
    with (dest/'adaptation.jsonl').open('w') as stream:
        for step in range(1,maxsteps+1):
            ix=torch.randint(len(h),(512,),device=r.device);batch=h[ix];opt.zero_grad(set_to_none=True)
            z=sae.encode(batch);rec=sae.decode(z);recon=(rec-batch).square().sum(-1).mean()/variance;sparse=.01*z.sum(-1).mean()/scale
            loss=recon+sparse;loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(sae.parameters(),1));opt.step();sae.project()
            stream.write(json.dumps(dict(step=step,recon=float(recon.detach()),sparse=float(sparse.detach()),grad_norm=gn,seconds=time.time()-beg))+'\n')
            if step%100==0:stream.flush();log(f'SAE layer{layer} adapt {step}/{maxsteps} FVU_train={float(recon):.4f}')
            if step%1000==0:
                m=fidelity(sae,layer);m.update(reconstruction_nll(r,sae,layer,f'step{step}'));dump(dest/f'step{step}.json',m)
                log(f'SAE layer{layer} step{step} validation: {m}')
                if passes(m):
                    sae.export(dest/'selected.npz');best=dict(step=step,**m);break
    final=best or m
    if best is None:sae.export(dest/'failed_final.npz')
    dump(dest/'result.json',dict(status='PASS' if best else 'SAE_ADAPTATION_FAILED',layer=layer,adapted=True,initial=initial,selected=final,steps=step,source_sha256=sha(p),selected_sha256=sha(dest/'selected.npz') if best else None,
                               adaptation=dict(batch=512,lr=1e-4,sparsity_coefficient=.01,thresholds_frozen=True,decoder_row_norms_fixed=True,max_steps=maxsteps),replay_scope='general reference replay; final group-specific checks remain required'))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['extract','adapt']);ap.add_argument('--layer',type=int,default=12);a=ap.parse_args()
    if a.stage=='extract':extract()
    else:adapt(a.layer)
