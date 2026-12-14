"""Read-only CAA alpha1 assets exposed through a new project-ASR output view."""
from __future__ import annotations
import importlib
import os
from pathlib import Path
import sys

import runtime as legacy
from runtime import read, sha, link, control_id, tensor_sha
from generate_safety import frozen

ROOT=legacy.ROOT
BASE=ROOT/'experiment/outputs/reviewer_w78h_caa_project_asr_20261110'
SOURCE_BASE=legacy.BASE
MODELS=legacy.MODELS
TASKS=legacy.TASKS
METHODS=('off','CAA','SSV','OPIUM')


def initialize(model,task,base=BASE):
    base=Path(base).resolve();source=SOURCE_BASE/'models'/model/task
    assert model in MODELS and task in TASKS and base!=SOURCE_BASE.resolve()
    out=base/'models'/model/task
    out.mkdir(parents=True,exist_ok=True)
    assert out.resolve()==out and not out.is_symlink()
    for name in ('directions','controls','tc','support.pt'):
        link(out/name,source/name)
    if (source/'legacy_library_hashes.json').exists():
        link(out/'legacy_library_hashes.json',source/'legacy_library_hashes.json')
    controls={}
    for branch in ('T','S_seed42'):
        p=source/'directions'/f'{branch}.pt';done=read(p.with_suffix('.complete.json'))
        assert done['direction_sha256']==sha(p)
        controls[f'{branch}/CAA']=dict(path=str(p.resolve()),sha256=sha(p))
        for method in ('SSV','OPIUM'):
            p=source/'controls'/f'{branch}_{method}_seed42/vector.pt';done=read(p.parent/'complete.json')
            assert done['vector_sha256']==sha(p) and done['backbone_and_TC_frozen']
            controls[f'{branch}/{method}']=dict(path=str(p.resolve()),sha256=sha(p))
    old=read(source/'protocol.json')
    protocol={**old,'run_kind':'Frozen CAA alpha1 controls with original-project safety data and judgment',
        'control_retraining':False,'TC_retraining':False,'controls_refitted_this_run':False,
        'target_results_recomputed':False,'source_base':str(SOURCE_BASE),
        'source_protocol':str(source/'protocol.json'),'source_protocol_sha256':sha(source/'protocol.json'),
        'source_control_files':controls,'source_fit_configuration':old['fit'],
        'deployment_alpha':1.,'deployment_alphas':[1.],'fresh_off_alpha':0.,
        'physical_comparison':'Unchanged independent original/STR normalization; same alpha is not matched physical strength.',
        'generation_mask_policy':'Preserve original CAA-pilot response boundary to match unchanged target results.'}
    protocol.pop('fit',None)
    frozen(out/'protocol.json',protocol)
    (out/'audits').mkdir(exist_ok=True)
    assert (out/'audits').resolve()==out/'audits'
    return out,protocol


class Runtime(legacy.Runtime):
    def __init__(self,model,task,base=BASE):
        self.key,self.task=model,task
        self.base,self.source_base=Path(base).resolve(),SOURCE_BASE
        self.out,self.protocol=initialize(model,task,self.base)
        assert 'core' not in sys.modules,'One model/task per process'
        if model=='gemma3_4b':os.environ['NEUROSEP_V167_OUT']=str(self.out)
        else:os.environ.update(NEUROSEP_V168_OUT=str(self.out),NEUROSEP_V168_MODEL=model)
        sys.path.insert(0,str(MODELS[model]['code']))
        self.core=importlib.import_module('core')
        assert self.core.OUT.resolve()==self.out
        self.core.setup(42)
        self.tokenizer,self.model,_=self.core.base_load('T')
        self.pair=self.core.Pair(self.model,1);self.pair.tc.requires_grad_(False)
        self.torch=self.core.torch
        self.support=self.torch.load(self.out/'support.pt',weights_only=True)
        assert self.support.ndim==1 and len(self.support)==len(self.support.unique())==256
        self.tc_hashes={};self.model.eval();self.token_audit=[]
        assert all(not p.requires_grad for p in self.model.parameters())
        self.letters={k:self.tokenizer.encode(k,add_special_tokens=False) for k in 'AB'}
        self.open_paren=self.tokenizer.encode('(',add_special_tokens=False)


def load_control(s,method,seed=42):
    assert method in METHODS and seed==42
    branch='T' if s.which=='T' else 'S_seed42'
    direction=s.torch.load(s.out/'directions'/f'{branch}.pt',weights_only=True)
    s.b=float(direction['b'])
    payload=legacy.load_control(s,method,seed,0 if method=='off' else 1)
    vector=s.c.vector
    if vector is not None:
        assert s.torch.isfinite(vector).all()
        assert abs(float(s.c.norm(vector))/s.b-1)<2e-5
        assert payload['source_sha256']==s.protocol['source_control_files'][f'{branch}/{method}']['sha256']
    payload.update(source_base=str(SOURCE_BASE),source_protocol_sha256=s.protocol['source_protocol_sha256'],
        controls_retrained=False,controls_refitted_this_run=False,target_results_recomputed=False,
        vector_bytes_sha256=tensor_sha(vector) if vector is not None else None,
        effective_nominal_norm=float(s.c.norm(vector)) if vector is not None else 0.,
        backbone_and_TC_frozen=True)
    return payload
