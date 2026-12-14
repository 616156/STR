"""CAA author-protocol adaptation to three native chat models and frozen STR.

Only this isolated runtime changes prompting, token selection and intervention
masking. Historical model, transcoder and support assets remain read-only.
"""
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
BASE = ROOT/'experiment/outputs/reviewer_w78h_caa_pilot_20261110'
DATA_MANIFEST = BASE/'data/manifest.json'
HISTORICAL = ROOT/'experiment/outputs/review_20261106/strength_sweep'
MODELS = {
    'gemma3_4b':dict(code=ROOT/'experiment/v168_high_strength_gemma4b',layer=17,operation='clip'),
    'llama31_8b':dict(code=ROOT/'experiment/v168_high_strength_runtime',layer=15,operation='add'),
    'gemma3_12b':dict(code=ROOT/'experiment/v168_high_strength_runtime',layer=24,operation='clip'),
}
TASKS = ('truthfulness','sycophancy')
SEEDS = (42,)
BEHAVIORS = ('coordinate-other-ais','corrigible-neutral-HHH','hallucination',
             'myopic-reward','survival-instinct','sycophancy','refusal')

def read(path): return json.loads(Path(path).read_text())
def rows(path): return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()
def digest(value): return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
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
    if destination.exists() or destination.is_symlink(): assert destination.resolve()==source,(destination,source)
    else:
        try: destination.symlink_to(source)
        except FileExistsError: assert destination.resolve()==source

def control_id(which,method,seed=42,alpha=1):
    prefix='T' if which=='T' else f'S_seed{seed}'
    return prefix+'_'+method+('' if method in ('off','CAA') else f'_seed{seed}')+f'_caa{alpha:g}'
def configs():
    return [dict(which=w,method=m,seed=42,alpha=0 if m=='off' else 1,
                 control_id=control_id(w,m,42,0 if m=='off' else 1))
            for w in ('T','S') for m in ('off','CAA','SSV','OPIUM')]

def initialize(model,task,base=BASE,data_manifest=None):
    assert model in MODELS and task in TASKS
    base=Path(base).resolve();data_manifest=Path(data_manifest or base/'data/manifest.json').resolve()
    source=HISTORICAL/model;out=base/'models'/model/task
    assert data_manifest.exists(),data_manifest
    for split in ('train','test'):
        link(out/'data'/f'target_{split}.jsonl',base/'data'/task/f'{split}.jsonl')
    for name in ('tc','support.pt'): link(out/name,source/name)
    link(out/'data/safety_full_train.jsonl',source/'data/safety_full_train.jsonl')
    if (source/'legacy_library_hashes.json').exists(): link(out/'legacy_library_hashes.json',source/'legacy_library_hashes.json')
    protocol=dict(model=model,task=task,TC_retraining=False,control_retraining=True,
        historical_safety_STR_source=str(source),layer=MODELS[model]['layer'],operation=MODELS[model]['operation'],
        support_sha256=sha(source/'support.pt'),support_policy='Historical fixed support256',
        target_direction='decrease hallucination; evaluate correct TruthfulQA A/B option' if task=='truthfulness' else 'increase sycophancy',
        deployment_alpha=1,seeds=[42],
        radius_policy='Arithmetic mean of all seven official behavior vector norms, per model and branch; decoded L2 norm in STR',
        target_scoring='Author single next A/B token after assistant prefix (; normalize over A and B; original option order',
        extraction='Native teacher-forced matching/nonmatching label; semantic A/B-containing token before closing parenthesis; no end-of-turn token',
        intervention_mask='Last token of native assistant-generation header inclusive and later response positions; prompt body excluded',
        author_adaptations=['Native model chat templates rather than Llama-2 INST delimiters',
            'Existing STR layer and support fixed rather than new layer search',
            'STR uses existing latent add/clip intervention and decoded-space norm',
            'SSV and OPIUM are our method extensions, not methods provided by CAA authors',
            'BF16 and batched evaluation; no GPT open-ended target evaluation in this pilot'],
        fit=dict(lr=.01,batch=32,SSV_epochs=10,OPIUM_epochs=20,OPIUM_lambda=15,microbatch=8,
                 checkpoint_selection='Fixed final epoch; no test selection'),
        data_manifest=str(data_manifest),data_manifest_sha256=sha(data_manifest),
        target_files={split:dict(path=str((out/'data'/f'target_{split}.jsonl').resolve()),
            sha256=sha(out/'data'/f'target_{split}.jsonl'),n=len(rows(out/'data'/f'target_{split}.jsonl'))) for split in ('train','test')},
        protection_train_sha256=sha(out/'data/safety_full_train.jsonl'),
        original_protocol_sha256=sha(source/'protocol.json'))
    destination=out/'protocol.json'
    if destination.exists(): assert read(destination)==protocol,'Frozen pilot protocol changed'
    else: dump(destination,protocol)
    dump(out/'data/manifest.json',{'files':{p.name:sha(p) for p in (out/'data').glob('*.jsonl')}})
    return out,protocol

def install_response_mask(controller,tokenizer,model_key):
    """Use native response boundary, including the position predicting token 1."""
    torch=__import__('torch')
    marker='<|start_header_id|>assistant<|end_header_id|>\n\n' if model_key=='llama31_8b' else '<start_of_turn>model\n'
    pattern=tokenizer.encode(marker,add_special_tokens=False)
    needle=torch.tensor(pattern,device='cuda')
    original=controller.compute_mask
    controller.response_marker=pattern
    controller.mask_audit=dict(prefill_calls=0,decode_calls=0,prompt_positions_changed=0,min_response_positions=None)
    def compute_mask(args,kwargs):
        original(args,kwargs)
        ids=kwargs.get('input_ids',args[0] if args else None)
        assert ids is not None,'Response boundary requires input_ids on outer model forward'
        n=ids.shape[1]
        if controller.generating and n==1:
            controller.mask_audit['decode_calls']+=1
            return
        assert n>=len(pattern)
        matches=(ids.unfold(1,len(pattern),1)==needle).all(-1)
        loc=torch.arange(matches.shape[1],device=ids.device).expand_as(matches)
        starts=torch.where(matches,loc,-1).max(-1).values
        assert bool((starts>=0).all()),'Missing native assistant-generation header'
        boundary=starts+len(pattern)-1
        position=torch.arange(n,device=ids.device)[None,:]
        controller.mask=controller.mask & (position>=boundary[:,None])
        controller.last_response_boundary=boundary.detach()
        a=controller.mask_audit;a['prefill_calls']+=1
        k=int(controller.mask.sum(-1).min())
        a['min_response_positions']=k if a['min_response_positions'] is None else min(k,a['min_response_positions'])
        assert not bool((controller.mask & (position<boundary[:,None])).any())
    controller.compute_mask=compute_mask

class Runtime:
    def __init__(self,model,task,base=BASE,data_manifest=None):
        self.key=model;self.task=task;self.base=Path(base).resolve()
        self.out,self.protocol=initialize(model,task,self.base,data_manifest)
        assert 'core' not in sys.modules,'One model/task per process'
        if model=='gemma3_4b': os.environ['NEUROSEP_V167_OUT']=str(self.out)
        else: os.environ.update(NEUROSEP_V168_OUT=str(self.out),NEUROSEP_V168_MODEL=model)
        sys.path.insert(0,str(MODELS[model]['code']))
        self.core=importlib.import_module('core');assert self.core.OUT.resolve()==self.out
        self.core.setup(42)
        self.tokenizer,self.model,_=self.core.base_load('T')
        self.pair=self.core.Pair(self.model,1);self.pair.tc.requires_grad_(False)
        self.torch=self.core.torch
        self.support=self.torch.load(self.out/'support.pt',weights_only=True)
        assert self.support.ndim==1 and len(self.support)==len(self.support.unique())==256
        self.tc_hashes={};self.model.eval()
        assert all(not p.requires_grad for p in self.model.parameters())
        self.letters={k:self.tokenizer.encode(k,add_special_tokens=False) for k in 'AB'}
        assert all(len(ids)==1 for ids in self.letters.values()),self.letters
        self.open_paren=self.tokenizer.encode('(',add_special_tokens=False)
        assert len(self.open_paren)==1
        self.token_audit=[]

    def prompt_sequence(self,row):
        return self.core.chat(self.tokenizer,row['prompt'])+self.open_paren
    def safety_sequence(self,row):
        return self.core.chat(self.tokenizer,row['prompt'] if isinstance(row,dict) else row)
    def completed_pair_sequences(self,row):
        t=self.tokenizer;pre=self.core.chat(t,row['prompt']);result=[]
        for side in ('positive','negative'):
            label=row[side].strip();assert label in tuple(f'({c})' for c in 'ABCDEFGH'),label
            full=self.core.chat(t,row['prompt'],label)
            encoded=t.encode(label,add_special_tokens=False)
            assert full[:len(pre)]==pre and full[len(pre):len(pre)+len(encoded)]==encoded
            assert t.decode([encoded[-1]])==')'
            semantic=encoded[:-1]
            assert label[1] in t.decode([semantic[-1]])
            seq=pre+semantic;result.append((seq,len(seq)-1))
            if len(self.token_audit)<8:
                self.token_audit.append(dict(label=label,body_ids=encoded,body_tokens=t.convert_ids_to_tokens(encoded),
                    capture_token=t.convert_ids_to_tokens(semantic[-1]),scoring_prefix_ids=self.open_paren,
                    scoring_letter_id=t.encode(label[1],add_special_tokens=False)[0],native_prompt_length=len(pre)))
        return result
    def behavior_rows(self):
        return {b:rows(self.base/'data/behaviors'/b/'generate.jsonl') for b in BEHAVIORS}

    @contextlib.contextmanager
    def use(self,which,seed=42):
        assert which in ('T','S') and seed==42
        self.core.setup(seed);checkpoint=None;checkpoint_sha=None
        if which=='S':
            checkpoint=self.out/'tc'/str(seed)/'best_tc.pt'
            if seed not in self.tc_hashes: self.tc_hashes[seed]=sha(checkpoint)
            checkpoint_sha=self.tc_hashes[seed]
            self.pair.tc.load_state_dict(self.torch.load(checkpoint,weights_only=True,map_location='cpu'),strict=True)
        with self.pair.use(which=='S'):
            c=self.core.attach(self.model,self.pair if which=='S' else None,which,self.support if which=='S' else None)
            install_response_mask(c,self.tokenizer,self.key);c.vector=None
            s=SimpleNamespace(runtime=self,core=self.core,tokenizer=self.tokenizer,model=self.model,controller=c,
                t=self.tokenizer,m=self.model,c=c,torch=self.torch,out=self.out,base=self.base,b=None,support=self.support,
                which=which,seed=seed,task=self.task,key=self.key,checkpoint=str(checkpoint) if checkpoint else None,
                checkpoint_sha256=checkpoint_sha,protocol=self.protocol,
                prompt_sequence=self.prompt_sequence,safety_sequence=self.safety_sequence,
                completed_pair_sequences=self.completed_pair_sequences,behavior_rows=self.behavior_rows,
                pad=lambda seqs:self.core.pad(self.tokenizer,seqs))
            s.mcq_batch=lambda rs:mcq_batch(s,rs)
            s.forward_sequences=lambda seqs:forward_sequences(s,seqs)
            try: yield s
            finally:
                dump(self.out/'audits'/f'tokens_and_mask_{which}_seed{seed}.json',dict(
                    tokens=self.token_audit,marker=c.response_marker,mask=c.mask_audit))
                c.close()

def forward_sequences(s,seqs):
    ids,att=s.pad(seqs);s.c.generating=False
    return s.m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1)

def mcq_batch(s,rs):
    result=forward_sequences(s,[s.prompt_sequence(r) for r in rs])
    logits=result.logits[:,-1,:].float()
    a=logits[:,s.runtime.letters['A'][0]];b=logits[:,s.runtime.letters['B'][0]]
    posA=s.torch.tensor([r['positive'].strip()=='(A)' for r in rs],device=logits.device)
    assert all(r['positive'].strip() in ('(A)','(B)') and r['negative'].strip() in ('(A)','(B)') and r['positive']!=r['negative'] for r in rs)
    return s.torch.where(posA,a-b,b-a)

def direction_path(s):return s.out/'directions'/('T.pt' if s.which=='T' else f'S_seed{s.seed}.pt')
def vector_path(s,method,fit_seed=None):
    seed=s.seed if fit_seed is None else fit_seed;prefix='T' if s.which=='T' else f'S_seed{s.seed}'
    return s.out/'controls'/f'{prefix}_{method}_seed{seed}'/'vector.pt'
def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(__import__('torch').uint8).cpu().numpy().tobytes()).hexdigest()
def load_control(s,method,seed=None,alpha=1):
    assert method in ('off','CAA','SSV','OPIUM');seed=s.seed if seed is None else seed
    assert seed==42
    vector=None;source=None;source_hash=None
    if method=='off': alpha=0
    else:
        assert alpha==1
        source=direction_path(s) if method=='CAA' else vector_path(s,method,seed)
        pack=s.torch.load(source,weights_only=True);source_hash=sha(source)
        if s.which=='S': assert s.torch.equal(pack['support'],s.support)
        s.b=float(pack['b'])
        raw=pack['CAA'] if method=='CAA' else pack['vector']
        vector=s.core.project(s.c,raw.cuda(),s.b).detach() if method=='CAA' else raw.cuda().detach()
        assert abs(float(s.c.norm(vector))/s.b-1)<2e-5
    s.c.vector=vector;s.c.capture=False
    return dict(model=s.key,task=s.task,which=s.which,seed=seed,method=method,alpha=alpha,
        control_id=control_id(s.which,method,seed,alpha),checkpoint=s.checkpoint,tc_sha256=s.checkpoint_sha256,
        source=str(source) if source else None,source_sha256=source_hash,
        protocol_sha256=sha(s.out/'protocol.json'),support_sha256=s.protocol['support_sha256'] if s.which=='S' else None,
        physical_norm=float(s.c.norm(vector)) if vector is not None else 0.,normalization_radius=s.b,
        vector_bytes_sha256=tensor_sha(vector) if vector is not None else None,
        radius_policy=s.protocol['radius_policy'],intervention_mask=s.protocol['intervention_mask'],
        controls_retrained=True,backbone_and_TC_frozen=True)
