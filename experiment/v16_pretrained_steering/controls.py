"""Common block-17 post-residual dense interface and corresponding loss positions."""
from common import *
class Control:
 def __init__(self,model,delta=None):
  self.delta=delta;self.alpha=0.;self.starts=None;self.last=None
  def hook(mod,inp,out):
   self.last=out
   if self.delta is None or self.alpha==0:return out
   positions=torch.arange(out.shape[1],device=out.device)[None,:]
   # None means generation: only last prefill position, then each 1-token decode.
   starts=torch.full((out.shape[0],1),out.shape[1]-1,device=out.device) if self.starts is None else self.starts[:,None]
   mask=(positions>=starts).to(out.dtype)[...,None]
   return out+mask*(self.alpha*self.delta).to(out.dtype)
  self.handle=block(model).register_forward_hook(hook)
 def close(self):self.handle.remove();self.last=None

def teacher_batch(tok,rs,max_length=1024):
 seqs=[];starts=[];ends=[]
 for r in rs:
  prefix=encode(tok,r['prompt']);whole=encode(tok,r['prompt'],r['answer']);assert whole[:len(prefix)]==prefix,'chat template prefix mismatch'
  seqs.append(whole[:max_length]);starts.append(len(prefix)-1);ends.append(assistant_content_end(tok,whole,len(prefix)))
 assert all(st<len(seq)-1 for st,seq in zip(starts,seqs)),'prompt over maximum length; explicit length handling needed'
 length=max(map(len,seqs));ids=torch.full((len(rs),length),tok.pad_token_id,dtype=torch.long,device='cuda');att=torch.zeros_like(ids)
 for i,seq in enumerate(seqs):ids[i,:len(seq)]=torch.tensor(seq,device='cuda');att[i,:len(seq)]=1
 starts=torch.tensor(starts,device='cuda');mask=(torch.arange(length-1,device='cuda')[None,:]>=starts[:,None]) & att[:,1:].bool() & (torch.arange(1,length,device='cuda')[None,:]<=torch.tensor(ends,device='cuda')[:,None])
 return ids,att,starts,mask

def answer_nll(logits,ids,mask):
 labels=ids[:,1:];loss=torch.nn.functional.cross_entropy(logits[:,:-1].float().transpose(1,2),labels,reduction='none');return ((loss*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()
