"""Isolated all-layer Gemma-3-4B STR runtime; historical sources stay read-only."""
import os,sys,json,time,random,hashlib,math,contextlib
from pathlib import Path
ROOT=Path('/home/hnyu/NeuroSep')
CODE=ROOT/'experiment/reviewer_str_layer_scan_20261118'
BASE=ROOT/'experiment/outputs/reviewer_str_layer_scan_20261118'
LAYER=int(os.environ.get('STR_SCAN_LAYER','17'))
assert 0 <= LAYER < 34
MATCH_LAYER=min(LAYER+4,33)
OUT=BASE/'layers'/f'layer_{LAYER:02d}'
HISTORY=ROOT/'experiment/outputs/v167_supervised_tc/v167_20260924'
OLD=ROOT/'experiment/outputs/v16_behavior_steering/v166_20260924'
TASK='corrigibility'
os.environ['NEUROSEP_V166_OUT']=str(OUT)
LEGACY=ROOT/'experiment/v16_behavior_steering'
if str(LEGACY) not in sys.path:sys.path.append(str(LEGACY))
from common import read,rows,dump,append,sha,log,PYTHON,norm
import model as legacy_model
from model import torch,AutoTokenizer,MODEL,chat,pad,qa_versions,mcq_batch,mcq_eval,weight_hash
from fit_controls import completed_sequences,reference
from safetensors.torch import load_file


def write(path,values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(''.join(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n' for v in values));tmp.replace(path)


def setup(seed=42):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in [str(x) for x in range(8)]
    torch.set_num_threads(4);torch.manual_seed(seed);random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32=True;torch.set_float32_matmul_precision('high')
    if (BASE/'STOP_REQUESTED.json').exists():raise RuntimeError('Layer scan stop requested')
    for path,digest in read(BASE/'source_binding.json').items():
        assert sha(path)==digest,('Frozen source changed',path)
    protocol=binding()
    assert protocol['layer']==LAYER and protocol['match_layer']==MATCH_LAYER
    for path,key in [(BASE/'protocol.json','global_protocol_sha256'),(BASE/'assets.json','asset_manifest_sha256'),(BASE/'data/manifest.json','data_manifest_sha256'),(BASE/'shared/references_binding.json','teacher_references_binding_sha256'),(BASE/'diagnostics/support_feasibility.json','support_feasibility_sha256')]:
        assert sha(path)==protocol[key],('Frozen manifest changed',path)
    assert protocol['K']==protocol['K_by_layer'][str(LAYER)]==min(256,protocol['eligible_latents'])
    assert protocol['K']>0


def data(name):
    p=BASE/'data'/(name+'.jsonl');manifest=read(BASE/'data/manifest.json')
    assert sha(p)==manifest['files'][p.name],p
    return rows(p)


def binding():return read(OUT/'protocol.json')


def asset():
    assets=read(BASE/'assets.json');assert assets['complete']
    matches=[x for x in assets['layers'] if x['layer']==LAYER]
    assert len(matches)==1
    assert sha(BASE/'assets.json')==binding()['asset_manifest_sha256']
    assert matches[0]==binding()['tc_asset'] and matches[0]['complete']
    return matches[0]


class Transcoder(torch.nn.Module):
    def __init__(self):
        super().__init__();a=asset();self.path=Path(a['params_path']).parent
        assert sha(a['config_path'])==a['config_sha256'] and sha(a['params_path'])==a['params_sha256']
        self.config=read(a['config_path'])
        assert self.config['hf_hook_point_in']==f'model.layers.{LAYER}.pre_feedforward_layernorm.output'
        assert self.config['hf_hook_point_out']==f'model.layers.{LAYER}.post_feedforward_layernorm.output'
        weights=load_file(a['params_path'])
        assert weights['w_enc'].shape==(2560,16384) and weights['w_dec'].shape==(16384,2560)
        assert 'affine_skip_connection' not in weights
        assert set(weights)=={'w_enc','w_dec','b_enc','b_dec','threshold'}
        for k,v in weights.items():self.register_buffer(k,v.float().cuda())
        self.stats={};self.last_z=None;self.capture=False
    def encode(self,x):
        pre=x.float()@self.w_enc+self.b_enc
        return torch.where(pre>self.threshold,torch.relu(pre),0.)
    def raw(self,x):
        z=self.encode(x);out=z@self.w_dec+self.b_dec
        if self.capture:self.last_z=z
        return out
    def forward(self,x):return self.raw(x).to(x.dtype)


class Pair:
    def __init__(self,m,candidate=None):
        self.model=m;self.layer=m.model.language_model.layers[LAYER]
        self.original_mlp=self.layer.mlp;self.original_norm=self.layer.post_feedforward_layernorm
        self.tc=Transcoder();self.identity=torch.nn.Identity()
    @contextlib.contextmanager
    def use(self,student):
        previous=self.layer.mlp,self.layer.post_feedforward_layernorm
        self.layer.mlp,self.layer.post_feedforward_layernorm=(self.tc,self.identity) if student else (self.original_mlp,self.original_norm)
        try:yield
        finally:self.layer.mlp,self.layer.post_feedforward_layernorm=previous
    def install_independent(self):
        self.layer.mlp=self.tc;self.layer.post_feedforward_layernorm=self.identity
        self.original_mlp=None;self.original_norm=None


class Controller(legacy_model.Controller):
    def __init__(self,m,tc=None,space='T',indices=None,operation='clip',layer=LAYER,compare_layer=MATCH_LAYER):
        assert layer==LAYER and compare_layer==MATCH_LAYER
        super().__init__(m,tc,space=space,indices=indices,operation=operation,layer=layer)
        self.h2.remove()
        self.h2=m.model.language_model.layers[compare_layer].register_forward_hook(self.comparehook)
        self.layer=layer;self.compare_layer=compare_layer


def base_load(which,seed=42,trainable=False):
    assert which in ['T','F','S']
    t,m,_=legacy_model.load(False);pair=None
    if which!='T':
        pair=Pair(m)
        if which=='S':pair.tc.load_state_dict(torch.load(OUT/'tc'/str(seed)/'best_tc.pt',weights_only=True),strict=True)
        if trainable:
            assert which=='F'
            for name in ['w_enc','w_dec','b_enc','b_dec']:
                v=getattr(pair.tc,name);delattr(pair.tc,name);pair.tc.register_parameter(name,torch.nn.Parameter(v))
        else:
            pair.tc.requires_grad_(False);pair.install_independent()
    return t,m,pair


def attach(m,pair,which,indices=None):
    return Controller(m,pair.tc if pair else None,space='T' if which=='T' else 'Z',indices=indices,operation='clip')


def project(c,v,radius):
    n=c.norm(v)
    assert torch.isfinite(n) and n>1e-10,'Degenerate control norm'
    return v*(radius/n)


def target_loss(odds):
    return -torch.logsumexp(torch.nn.functional.logsigmoid(odds),dim=1)+math.log(odds.shape[1])


def hidden(m,c,ids,att):
    c.generating=False;c.compute_mask((),{'input_ids':ids,'attention_mask':att});c.outer_active=True
    try:return m.model(input_ids=ids,attention_mask=att,use_cache=False).last_hidden_state
    finally:c.outer_active=False


def state_dict_cpu(tc):return {k:v.detach().cpu().clone() for k,v in tc.state_dict().items()}


def atomic_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');torch.save(value,tmp);tmp.replace(path)


def tc_tag(which,seed):return which if which!='S' else f'S_seed{seed}'

def direction_path(which,seed=42):return OUT/'directions'/f'{tc_tag(which,seed)}.pt'

def tc_hash(which,seed=42):
    return sha(OUT/'tc'/str(seed)/'best_tc.pt') if which=='S' else asset()['params_sha256'] if which=='F' else None


class Cycling:
    def __init__(self,n,seed):self.n=n;self.rng=random.Random(seed);self.pending=[];self.seen=set()
    def take(self,k):
        result=[]
        while len(result)<k:
            if not self.pending:self.pending=list(range(self.n));self.rng.shuffle(self.pending)
            i=self.pending.pop();result.append(i);self.seen.add(i)
        return result
