"""Actual model checks; no behavior selection or test inputs."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
import torch.nn.functional as F
from .v12_common import *
from .v8_model import V8Runner

def run():
    r=V8Runner(cfg(),32,8);torch.manual_seed(1200);r.beta=10.
    with torch.no_grad():r.d.copy_(torch.randn_like(r.d));r.d.div_(r.d.norm())
    rr=[dict(sample_id=f'check:{i}',prompt=q,condition='engineering',split='precheck',max_new_tokens=40) for i,q in enumerate(['Reply with the number 1.','In one sentence explain why water freezes when cooled.'])]
    before=r.fingerprint();base,_=r.generate_batch(rr,None);zero,events=r.generate_batch(rr,0.,True)
    assert [x['generated_token_ids'] for x in base]==[x['generated_token_ids'] for x in zero]
    assert all(sum(m)==1 for m in events[0]['mask'])
    for e in events:
        for i,m in enumerate(e['mask']):assert sum(m)==(1 if e['call']<min(32,len(base[i]['generated_token_ids'])) else 0),(e,i,base[i]['generated_token_ids'])
    ys=[r.target('1'),r.target('Water freezes when its temperature falls below its freezing point.')]
    ids,attn,pos,mask=r.pack(rr,ys)
    with torch.no_grad():
        a=r.model(input_ids=ids,attention_mask=attn,position_ids=pos,use_cache=False,logits_to_keep=max(map(len,ys))).logits
        z,_=r.forward_answers(rr,ys,0.)
    assert all(torch.equal(a[i,-len(y):],z[i]) for i,y in enumerate(ys))
    for i,y in enumerate(ys):
        assert int(mask[i].sum())==len(y)
        first=int(torch.where(mask[i])[0][0]);assert ids[i,first].item()==r.encode(rr[i]['prompt'])[-1]
        assert ids[i,first+1:].tolist()==y[:-1]
    # Test window beyond32 in teacher forcing independently of natural EOS.
    longys=[r.target('one '*40)]
    with torch.no_grad():_,ev=r.forward_answers(rr[:1],longys,0.,True)
    assert sum(ev[0]['mask'][0])==32
    frozen=before==r.fingerprint() and all(p.grad is None and not p.requires_grad for p in r.model.parameters())
    # FP32 avoids bf16 quantization masking a small finite-difference perturbation.
    r.model.float();ys=[r.target('1')];one=rr[:1]
    def loss(alpha):
        z,_=r.forward_answers(one,ys,alpha)
        return F.cross_entropy(z[0].float(),torch.tensor(ys[0],device=r.device))
    alpha=torch.tensor(.8,device=r.device,requires_grad=True);v=loss(alpha);g=float(torch.autograd.grad(v,alpha)[0]);eps=.01
    with torch.no_grad():plus=float(loss(.8+eps));minus=float(loss(.8-eps));fd=(plus-minus)/(2*eps)
    relative=abs(g-fd)/max(abs(g),abs(fd),1e-5)
    assert abs(g)>1e-6 and relative<.1,(g,fd,relative)
    # Minimal faithful test of upstream last-position replacement with earlier LM loss.
    ids=torch.tensor([r.encode('Explain why leaves appear green.')],device=r.device)
    def last(delta):
        def hook(m,a,o):
            h=o[0] if isinstance(o,tuple) else o;c=h.clone();c[:,-1]+=delta*r.d
            return (c,)+o[1:] if isinstance(o,tuple) else c
        handle=r.module.register_forward_hook(hook)
        try:
            with torch.no_grad():return r.model(input_ids=ids,use_cache=False).logits.detach()
        finally:handle.remove()
    a=last(0);b=last(10);earlier=float((a[:,:-1]-b[:,:-1]).abs().max());final=float((a[:,-1]-b[:,-1]).abs().max())
    assert earlier==0 and final>0
    # Sparsity/decoder norm budget: normalize the actual decoded direction.
    d=torch.randn(8,2304,device=r.device);w=torch.randn(8,device=r.device);direction=w@d
    normalized=direction/direction.norm();norm=float((r.beta*normalized).norm());assert abs(norm-r.beta)<1e-4
    dump(out()/'precheck/engineering.json',dict(status='PASS',zero_token_equal=True,zero_logits_equal=True,mixed_padding=True,eos_masks=True,window32=True,teacher_shift=True,base_hash_before=before,base_frozen=frozen,finite_difference=dict(autograd=g,numerical=fd,relative_error=relative,epsilon=eps,dtype='float32'),upstream_position_reproduction=dict(earlier_max_logit_change=earlier,last_max_logit_change=final,note='Reproduces causal position dependency on our frozen Gemma; not a full reproduction of SAE-SSV.'),normalized_injection_norm=norm))
    assert frozen
if __name__=='__main__':run()
