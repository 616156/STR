import sys,torch,random,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiment.src.v14_common import *
from experiment.src.v14_model import Runner
r=Runner('Qwen2.5-7B-Instruct');z=torch.load(modeldir(r.name)/'trained/DiffMean_l12/control.pt',map_location='cuda',weights_only=True);w=torch.nn.Parameter(z['direction']);spec=dict(z,method='SSV',direction=w);random.seed(42);opt=torch.optim.AdamW([w],lr=.01,weight_decay=0)
for step in range(10):
 batch=random.sample(data('train'),8);opt.zero_grad(set_to_none=True)
 for offset in range(0,8,2):
  with torch.autograd.detect_anomaly():
   loss=r.loss(batch[offset:offset+2],spec);print('forward',step,offset,float(loss.detach()),[x['sample_id'] for x in batch[offset:offset+2]],flush=True);(loss/4).backward()
 grad=float(w.grad.norm());print('gradient',step,grad,flush=True);assert math.isfinite(grad);torch.nn.utils.clip_grad_norm_([w],1.);opt.step()
