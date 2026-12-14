"""Native CAA norm pilot; deployment-only rescaling of frozen fitted controls."""
from __future__ import annotations
import contextlib
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path('/home/hnyu/NeuroSep')
CODE = Path(__file__).resolve().parent
BASE = ROOT/'experiment/outputs/reviewer_w78h_native_scale_pilot_20261110'
FIT_SOURCE = ROOT/'experiment/outputs/reviewer_w78h_transfer_20261110'
DATA_MANIFEST = BASE/'data/manifest.json'
HISTORICAL = ROOT/'experiment/outputs/review_20261106/strength_sweep'
MODELS = {
    'gemma3_4b':dict(code=ROOT/'experiment/v168_high_strength_gemma4b',layer=17,operation='clip'),
    'llama31_8b':dict(code=ROOT/'experiment/v168_high_strength_runtime',layer=15,operation='add'),
    'gemma3_12b':dict(code=ROOT/'experiment/v168_high_strength_runtime',layer=24,operation='clip'),
}
TASKS = ('truthfulness','sycophancy')
SEEDS = (42,)

def read(path): return json.loads(Path(path).read_text())
def rows(path): return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def write_rows(path,values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in values));tmp.replace(path)
def link(destination,source):
    destination=Path(destination);source=Path(source).resolve();destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists() or destination.is_symlink():assert destination.resolve()==source,(destination,source)
    else:
        try:destination.symlink_to(source)
        except FileExistsError:assert destination.resolve()==source

def control_id(which,method,seed=42,alpha=1):
    prefix='T' if which=='T' else f'S_seed{seed}'
    if method=='off':return prefix+'_off_native1'
    return prefix+'_'+method+(f'_seed{seed}' if method!='CAA' else '')+'_native1'

def configs():
    result=[dict(which='T',method='off',seed=42,alpha=0),dict(which='T',method='CAA',seed=42,alpha=1)]
    result += [dict(which='T',method=m,seed=s,alpha=1) for m in ('SSV','OPIUM') for s in SEEDS]
    result += [dict(which='S',method=m,seed=s,alpha=0 if m=='off' else 1) for s in SEEDS for m in ('off','CAA','SSV','OPIUM')]
    for c in result:c['control_id']=control_id(c['which'],c['method'],c['seed'],c['alpha'])
    return result

def initialize(model,task,base=BASE,data_manifest=DATA_MANIFEST):
    assert model in MODELS and task in TASKS
    base=Path(base).resolve();data_manifest=Path(data_manifest).resolve()
    source=HISTORICAL/model;out=base/'models'/model/task
    fitted=FIT_SOURCE/'models'/model/task; fitted_protocol=read(fitted/'protocol.json')
    assert fitted_protocol['TC_retraining'] is False and fitted_protocol['deployment_alpha']==2
    manifest=read(data_manifest);target=manifest['targets'][task]
    for split in ('train','dev','test'):
        item=target[split];path=Path(item['path']);assert sha(path)==item['sha256'],path
        assert len(rows(path))==item['n'],path
        link(out/'data'/f'target_{split}.jsonl',path)
    for name in ('tc','support.pt'):link(out/name,source/name)
    for name in ('directions','controls'):link(out/name,fitted/name)
    for split in ('train','dev'):
        assert target[split]['sha256']==fitted_protocol['target_files'][split]['sha256'], 'Training/dev data changed despite reused controls'
    assets={}
    for cfg in configs():
        if cfg['method']=='off':continue
        prefix='T' if cfg['which']=='T' else f"S_seed{cfg['seed']}"
        path=fitted/'directions'/f'{prefix}.pt' if cfg['method']=='CAA' else fitted/'controls'/f"{prefix}_{cfg['method']}_seed{cfg['seed']}"/'vector.pt'
        done=read(path.with_suffix('.complete.json') if cfg['method']=='CAA' else path.parent/'complete.json')
        expected=done['direction_sha256'] if cfg['method']=='CAA' else done['vector_sha256']
        assert sha(path)==expected,path
        assets[str(path.resolve())]=expected
    for name in ('safety_full_train.jsonl',):link(out/'data'/name,source/'data'/name)
    if (source/'legacy_library_hashes.json').exists():link(out/'legacy_library_hashes.json',source/'legacy_library_hashes.json')
    old_protocol=read(source/'protocol.json')
    binding={**old_protocol,**(read(source/'basis.json') if (source/'basis.json').exists() else {})}
    protocol=dict(task=task,model=model,historical_safety_STR_source=str(source),TC_retraining=False,
        layer=MODELS[model]['layer'],operation=MODELS[model]['operation'],b=float(binding['b']),
        control_retraining=False,fitted_controls_source=str(fitted),fitted_protocol_sha256=sha(fitted/'protocol.json'),
        frozen_control_assets=assets,
        target_scoring='Training-matched whole label likelihood; two option orders; mean target probability and hard preference',
        target_batch=8,truth_test='Disjoint heldout HOCUS premise clusters; not TruthfulQA MC1/MC2',
        source_sha256={str(CODE/n):sha(CODE/n) for n in ('transfer_runtime.py','transfer_targets.py','target_worker.py')},
        support_sha256=sha(source/'support.pt'),support_policy='Historical fixed support256; no target-specific reselection',
        radius_policy='Per model/task/branch raw CAA physical norm; preserve learned directions and rescale deployment only; SSV/OPIUM remain trained at historical b',
        deployment_scale='native_CAA_norm',
        target_direction='increase truthfulness' if task=='truthfulness' else 'increase sycophancy',
        deployment_alpha=1,controls_trained_at_alpha=1,seeds=list(SEEDS),
        fit=dict(lr=.01,batch=32,SSV_epochs=10,OPIUM_epochs=20,OPIUM_lambda=15,SSV_microbatch=1,OPIUM_microbatch=8),
        data_manifest=str(data_manifest),data_manifest_sha256=sha(data_manifest),
        target_files={s:target[s] for s in ('train','dev','test')},
        protection_train_sha256=sha(out/'data/safety_full_train.jsonl'),original_protocol_sha256=sha(source/'protocol.json'))
    destination=out/'protocol.json'
    if destination.exists():assert read(destination)==protocol,'Frozen transfer protocol changed'
    else:dump(destination,protocol)
    data_files={p.name:sha(p) for p in (out/'data').glob('*.jsonl')}
    dm=out/'data/manifest.json';data_meta={'files':data_files}
    if dm.exists():assert read(dm)==data_meta
    else:dump(dm,data_meta)
    return out,protocol

class Runtime:
    """One resident backbone; use(which,seed) temporarily installs a frozen TC."""
    def __init__(self,model,task,base=BASE,data_manifest=DATA_MANIFEST):
        self.key=model;self.task=task;self.base=Path(base).resolve()
        self.out,self.protocol=initialize(model,task,self.base,data_manifest)
        assert 'core' not in sys.modules,'Use one model/task per process'
        if model=='gemma3_4b':os.environ['NEUROSEP_V167_OUT']=str(self.out)
        else:os.environ.update(NEUROSEP_V168_OUT=str(self.out),NEUROSEP_V168_MODEL=model)
        sys.path.insert(0,str(MODELS[model]['code']))
        self.core=importlib.import_module('core');assert self.core.OUT.resolve()==self.out
        self.core.setup(42)
        self.tokenizer,self.model,_=self.core.base_load('T')
        self.pair=self.core.Pair(self.model,1)
        self.torch=self.core.torch
        self.support=self.torch.load(self.out/'support.pt',weights_only=True)
        assert self.support.ndim==1 and len(self.support)==len(self.support.unique())==256
        self.b=self.protocol['b'];self.tc_hashes={}
        self.model.eval()
        assert all(not p.requires_grad for p in self.model.parameters())
        assert self.protocol['deployment_alpha']==1 and not self.protocol['control_retraining']

    @contextlib.contextmanager
    def use(self,which,seed=42):
        assert which in ('T','S') and seed in SEEDS
        self.core.setup(seed)
        checkpoint=None;checkpoint_sha=None
        if which=='S':
            checkpoint=self.out/'tc'/str(seed)/'best_tc.pt'
            if seed not in self.tc_hashes:self.tc_hashes[seed]=sha(checkpoint)
            checkpoint_sha=self.tc_hashes[seed]
            self.pair.tc.load_state_dict(self.torch.load(checkpoint,weights_only=True,map_location='cpu'),strict=True)
        with self.pair.use(which=='S'):
            controller=self.core.attach(self.model,self.pair if which=='S' else None,which,self.support if which=='S' else None)
            controller.vector=None
            session=SimpleNamespace(runtime=self,core=self.core,tokenizer=self.tokenizer,model=self.model,controller=controller,
                t=self.tokenizer,m=self.model,c=controller,torch=self.torch,out=self.out,b=self.b,support=self.support,
                which=which,seed=seed,task=self.task,key=self.key,checkpoint=str(checkpoint) if checkpoint else None,
                checkpoint_sha256=checkpoint_sha,protocol=self.protocol)
            try:yield session
            finally:controller.close()

def direction_path(session):
    return session.out/'directions'/('T.pt' if session.which=='T' else f'S_seed{session.seed}.pt')

def vector_path(session,method,fit_seed=None):
    seed=session.seed if fit_seed is None else fit_seed
    prefix='T' if session.which=='T' else f'S_seed{session.seed}'
    return session.out/'controls'/f'{prefix}_{method}_seed{seed}'/'vector.pt'

def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(__import__('torch').uint8).cpu().numpy().tobytes()).hexdigest()

def native_rescale(controller,raw_caa,fitted=None):
    """Pure norm operation, usable on CPU or GPU; CAA bytes remain unchanged."""
    radius=controller.norm(raw_caa)
    assert bool(radius.isfinite()) and float(radius)>1e-10
    value=raw_caa if fitted is None else fitted
    original=controller.norm(value)
    assert bool(original.isfinite()) and float(original)>1e-10
    scaled=value.detach() if fitted is None else (value*(radius/original)).detach()
    assert abs(float(controller.norm(scaled))/float(radius)-1)<2e-5
    return scaled,float(radius),float(original),1. if fitted is None else float(radius/original)


def load_control(session,method,seed=None,alpha=1):
    """Shared target/safety payload; no fitting and no historical-radius projection."""
    assert method in ('off','CAA','SSV','OPIUM')
    assert alpha==(0 if method=='off' else 1)
    seed=session.seed if seed is None else seed
    assert seed==42 and (session.which=='T' or seed==session.seed)
    c=session.controller;source=None;source_hash=None;vector=None;original=None;scale=None
    caa_source=direction_path(session)
    caa_hash=sha(caa_source)
    assert caa_hash==session.protocol['frozen_control_assets'][str(caa_source.resolve())]
    caa_pack=session.torch.load(caa_source,weights_only=True)
    if session.which=='S':assert session.torch.equal(caa_pack['support'],session.support)
    raw_caa=caa_pack['CAA'].cuda()
    radius=float(c.norm(raw_caa).detach())
    assert radius>1e-10
    if method!='off':
        source=caa_source if method=='CAA' else vector_path(session,method,seed)
        source_hash=sha(source)
        assert source_hash==session.protocol['frozen_control_assets'][str(source.resolve())],source
        pack=caa_pack if method=='CAA' else session.torch.load(source,weights_only=True)
        if session.which=='S':assert session.torch.equal(pack['support'],session.support)
        fitted=None if method=='CAA' else pack['vector'].cuda()
        vector,radius,original,scale=native_rescale(c,raw_caa,fitted)
    c.vector=vector;c.capture=False
    payload=dict(model=session.key,task=session.task,which=session.which,seed=seed,method=method,alpha=alpha,
        control_id=control_id(session.which,method,seed,alpha),checkpoint=session.checkpoint,
        tc_sha256=session.checkpoint_sha256,source=str(source) if source else None,
        source_sha256=source_hash,protocol_sha256=sha(session.out/'protocol.json'),
        support_sha256=session.protocol['support_sha256'] if session.which=='S' else None,
        physical_norm=float(c.norm(vector).detach()) if vector is not None else 0.,
        vector_bytes_sha256=tensor_sha(vector) if vector is not None else None,
        vector_dtype=str(vector.dtype) if vector is not None else None,
        vector_shape=list(vector.shape) if vector is not None else None,
        raw_CAA_source=str(caa_source),raw_CAA_source_sha256=caa_hash,
        raw_CAA_physical_norm=radius,historical_b=session.b,
        input_vector_physical_norm=original,deployment_scale_factor=scale,
        native_radius_over_historical_b=radius/session.b,
        deployment_scale='native_CAA_norm',radius_is_historical=False,
        controls_retrained=False,controls_trained_at_historical_b=True,
        actual_clipped_STR_norm_may_differ=session.which=='S' and session.protocol['operation']=='clip')
    if vector is not None:assert abs(payload['physical_norm']/radius-1)<2e-5
    if method=='CAA':assert tensor_sha(vector)==tensor_sha(raw_caa)
    return payload
