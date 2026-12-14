"""Locally trainable JumpReLU SAE in the original Gemma Scope coordinates.

STE: Rajamanoharan et al. 2407.14435v2; SAELens JumpReLU/Step with
ste_to_input=False. True forward gates are retained; log thresholds stay positive.
"""
import hashlib
import numpy as np
import torch
from torch import nn

class JumpSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,theta,bandwidth):
        ctx.save_for_backward(x,theta);ctx.bandwidth=bandwidth
        return x*(x>theta)
    @staticmethod
    def backward(ctx,grad):
        x,theta=ctx.saved_tensors;b=ctx.bandwidth
        kernel=((x-theta).abs()<b/2).to(x.dtype)/b
        return grad*(x>theta),(-grad*theta*kernel).sum_to_size(theta.shape),None

class L0STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,theta,bandwidth):
        ctx.save_for_backward(x,theta);ctx.bandwidth=bandwidth
        return (x>theta).to(x.dtype)
    @staticmethod
    def backward(ctx,grad):
        x,theta=ctx.saved_tensors;b=ctx.bandwidth
        return torch.zeros_like(x),(-grad*((x-theta).abs()<b/2)/b).sum_to_size(theta.shape),None


def tensor_hash(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

class TrainableSAESubset(nn.Module):
    def __init__(self,base,target=10760,count=32,bandwidth=.05,indices=None):
        super().__init__();self.base=base;self.target=target;self.bandwidth=bandwidth
        if indices is None:
            w=base.W_dec;cos=(w@w[target])/(w.norm(dim=1)*w[target].norm())
            neighbors=sorted([i for i in range(len(w)) if i!=target],key=lambda i:(-abs(float(cos[i])),i))[:count-1]
            indices=[target]+neighbors
        self.register_buffer('indices',torch.tensor(indices,device=base.W_dec.device))
        self.encoder=nn.Parameter(base.W_enc[:,self.indices].T.clone())
        self.encoder_bias=nn.Parameter(base.b_enc[self.indices].clone())
        self.decoder=nn.Parameter(base.W_dec[self.indices].clone())
        self.log_threshold=nn.Parameter(base.threshold[self.indices].log().clone())
        self.register_buffer('decoder_norms',self.decoder.detach().norm(dim=1))
    @property
    def threshold(self):return self.log_threshold.exp()
    def pre(self,h):return h.float()@self.encoder.T+self.encoder_bias
    def encode_local(self,h):return JumpSTE.apply(self.pre(h).relu(),self.threshold,self.bandwidth)
    def l0_local(self,h):return L0STE.apply(self.pre(h).relu(),self.threshold,self.bandwidth).sum(-1)
    def target_z(self,h):
        a=h.float()@self.encoder[0]+self.encoder_bias[0]
        return JumpSTE.apply(a.relu(),self.threshold[0],self.bandwidth)
    def delta(self,h,c,mode='clamp',u=1.):
        if u==0:return torch.zeros_like(h,dtype=torch.float32)
        z=self.target_z(h)
        level=0. if mode=='ablate' else c
        return u*(level-z).unsqueeze(-1)*self.decoder[0]
    def reconstruct(self,h,frozen_part=None):
        if frozen_part is None:
            with torch.no_grad():
                z=self.base.encode(h);frozen_part=self.base.decode(z)-z[...,self.indices]@self.base.W_dec[self.indices]
        return frozen_part+self.encode_local(h)@self.decoder
    @torch.no_grad()
    def project(self):
        self.decoder.mul_((self.decoder_norms/self.decoder.norm(dim=1).clamp_min(1e-12)).unsqueeze(-1))
    def export(self,path):
        arrays={k:v.detach().cpu().numpy().copy() for k,v in self.base.state_dict().items()}
        idx=self.indices.cpu().numpy();arrays['W_enc'][:,idx]=self.encoder.detach().T.cpu().numpy()
        arrays['W_dec'][idx]=self.decoder.detach().cpu().numpy();arrays['b_enc'][idx]=self.encoder_bias.detach().cpu().numpy()
        arrays['threshold'][idx]=self.threshold.detach().cpu().numpy()
        np.savez(path,**arrays)
    def trainable_state(self):
        return {k:v.detach().cpu().clone() for k,v in self.state_dict().items() if not k.startswith('base.')}
    def load_trainable_state(self,d):self.load_state_dict(d,strict=False)

class LearnableDirection(nn.Module):
    def __init__(self,base,target=10760):
        super().__init__();self.direction=nn.Parameter(base.W_dec[target].clone())
        self.register_buffer('initial_norm',self.direction.detach().norm())
    def delta(self,h,c,mode='clamp',u=1.):return self.direction.expand_as(h.float())*(c*u)
    @torch.no_grad()
    def project(self):self.direction.mul_(self.initial_norm/self.direction.norm().clamp_min(1e-12))
    def trainable_state(self):return {k:v.detach().cpu().clone() for k,v in self.state_dict().items()}
    def load_trainable_state(self,d):self.load_state_dict(d)
