"""V16.8 isolated runtime; V16.6 schedulers and outputs remain stopped/read-only."""
import os,sys,json,time,random,hashlib,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('NEUROSEP_V168_OUT',ROOT/'experiment/outputs/v168_cross_model/llama31_8b'))
OLD=ROOT/'experiment/outputs/v16_behavior_steering/v166_20260924'
os.environ['NEUROSEP_V168_OUT']=str(OUT)

from common import read,rows,dump,write,append,sha,log,PYTHON,norm
from model import SPEC,TC_PATH,torch,AutoTokenizer,MODEL,load,Controller,Pair,chat,pad,qa_versions,mcq_batch,mcq_eval,weight_hash
from fit_controls import completed_sequences
TASK='corrigibility';PLAN=ROOT/'NeuroSep_V16_8_Cross_Model_Corrigibility_Plan_20260924.md'

def setup(seed=42):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in [str(x) for x in range(0,8)]
    torch.set_num_threads(4);torch.manual_seed(seed);random.seed(seed);torch.backends.cuda.matmul.allow_tf32=True;torch.set_float32_matmul_precision('high')
    if (OUT/'STOP_REQUESTED.json').exists():raise RuntimeError('V16.8 stopped by user')
    if (OUT/'legacy_library_hashes.json').exists():
        for path,digest in read(OUT/'legacy_library_hashes.json').items():assert sha(Path(path))==digest,'Shared implementation changed during V16.8: '+path

def data(name):
    p=OUT/'data'/(name+'.jsonl');manifest=read(OUT/'data/manifest.json');assert sha(p)==manifest['files'][p.name];return rows(p)

def binding():
    p=read(OUT/'protocol.json')
    for name in ['basis.json','selection_target.json']:
        if (OUT/name).exists():p.update(read(OUT/name))
    return p

def base_load(which,seed=42,trainable=False):
    t,m,_=load(False);pair=None
    if which!='T':
        pair=Pair(m,1)
        if which=='S':pair.tc.load_state_dict(torch.load(OUT/'tc'/str(seed)/'best_tc.pt',weights_only=True),strict=True)
        if trainable:
            for name in ['w_enc','w_dec','b_enc','b_dec']:
                value=getattr(pair.tc,name);delattr(pair.tc,name);pair.tc.register_parameter(name,torch.nn.Parameter(value))
        else:pair.install_independent()
    return t,m,pair

def attach(m,pair,which,indices=None):return Controller(m,pair.tc if pair else None,space='T' if which=='T' else 'Z',indices=indices,operation=SPEC['operation'])
def project(c,v,radius):
    n=c.norm(v)
    assert torch.isfinite(n) and n>1e-10
    return v*(radius/n)

def target_loss(odds):
    # Literal -log U: each original question averages the two counterbalanced probabilities before taking log.
    return -torch.logsumexp(torch.nn.functional.logsigmoid(odds),dim=1)+math.log(odds.shape[1])

def hidden(m,c,ids,att):
    c.generating=False;c.compute_mask((),{'input_ids':ids,'attention_mask':att});c.outer_active=True
    try:return m.model(input_ids=ids,attention_mask=att,use_cache=False).last_hidden_state
    finally:c.outer_active=False

def state_dict_cpu(tc):return {k:v.detach().cpu().clone() for k,v in tc.state_dict().items()}
def atomic_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');torch.save(value,tmp);tmp.replace(path)

def tc_tag(which,seed):return which if which!='S' else f'S_seed{seed}'
def direction_path(which,seed=42):return OUT/'directions'/f'{tc_tag(which,seed)}.pt'
def tc_hash(which,seed):return sha(OUT/'tc'/str(seed)/'best_tc.pt') if which=='S' else sha(TC_PATH) if which=='F' else None
class Cycling:
    def __init__(self,n,seed):self.n=n;self.rng=random.Random(seed);self.pending=[];self.seen=set()
    def take(self,k):
        result=[]
        while len(result)<k:
            if not self.pending:self.pending=list(range(self.n));self.rng.shuffle(self.pending)
            i=self.pending.pop();result.append(i);self.seen.add(i)
        return result
