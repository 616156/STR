"""Frozen-asset Qwen CAA revision: label-token extraction, instruction-end mask.

OPIUM fits a unit-radius parameter separately at each deployment alpha.
No old experiment code or results are modified by this module.
"""
from pathlib import Path
import argparse, os, sys, json, time, hashlib, random, math

ROOT = Path('/home/hnyu/NeuroSep')
PARSER = argparse.ArgumentParser()
PARSER.add_argument('--model', required=True, choices=['qwen3_8b','qwen3_14b'])
PARSER.add_argument('--out', required=True)
SUB = PARSER.add_subparsers(dest='mode', required=True)
for mode in ['directions','fit','smoke']:
    p = SUB.add_parser(mode)
    p.add_argument('--which', choices=['T','S'], required=True)
    p.add_argument('--seed', type=int, choices=[42,43,44], default=42)
    if mode == 'fit': p.add_argument('--alpha',type=int,choices=[1,2,3,4],required=True)
p = SUB.add_parser('eval'); p.add_argument('--config',required=True)
ARGS = PARSER.parse_args()
OUT = Path(ARGS.out).resolve()
SOURCE_CODE = ROOT/'experiment/reviewer2_qwen/models'/ARGS.model
SOURCE_OUT = ROOT/'experiment/outputs/reviewer2_qwen_20261110'/ARGS.model
os.environ['NEUROSEP_QWEN_OUT'] = str(OUT)
sys.path.insert(0,str(SOURCE_CODE))
import core, model, evaluate
from core import (torch, data, setup, base_load, binding, project, tc_hash, tc_tag,
                  direction_path, atomic_torch, Cycling, read, rows, dump, write,
                  append, sha, log, pad, chat, qa_versions, mcq_eval)
from model import Controller, completion_tokens
from fit_controls import reference


def control_dir(which,seed,alpha):
    return OUT/'controls'/f'{tc_tag(which,seed)}_OPIUM_seed{seed}_fit_a{alpha}'


def tensor_sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class RimskyController(Controller):
    """Token mask begins at the native user-end delimiter, inclusive.

    Full inputs are identified by the exact native generation-prefix suffix.
    Cached generation retains the original unpadded boundary. Continuation must
    explicitly subset these boundaries together with the KV cache.
    """
    def __init__(self,t,m,pair,which,support=None):
        self.tokenizer=t
        false=t.apply_chat_template([{'role':'user','content':''}],tokenize=True,
            add_generation_prompt=False,enable_thinking=False,return_dict=False)
        true=chat(t,'')
        assert true[:len(false)]==false
        end=t.convert_tokens_to_ids('<|im_end|>')
        boundary=max(i for i,z in enumerate(false) if z==end)
        assert t.decode(false[boundary+1:])=='\n'
        self.suffix=torch.tensor(true[boundary:],device='cuda')
        self.boundaries=None
        self.mask_counts={'full_forwards':0,'cached_forwards':0,'excluded_prompt_positions':0,
                          'included_boundary_positions':0,'continuation_subsets':0}
        super().__init__(m,pair.tc if pair else None,space='T' if which=='T' else 'Z',
                         indices=support if which!='T' else None,operation=core.SPEC['operation'])

    def infer_boundaries(self,ids,att):
        assert ids is not None and att is not None and ids.shape==att.shape
        n=len(self.suffix); assert ids.shape[1]>=n
        matches=(ids.unfold(1,n,1)==self.suffix).all(-1)
        matches &= att.bool().unfold(1,n,1).all(-1)
        loc=torch.arange(matches.shape[1],device=ids.device)[None,:]
        starts=torch.where(matches,loc,-1).max(-1).values
        assert bool((starts>=0).all()), 'Native assistant boundary not found'
        positions=att.long().cumsum(-1)-1
        return positions.gather(1,starts[:,None]).squeeze(1)

    def compute_mask(self,args,kwargs):
        super().compute_mask(args,kwargs)
        ids=kwargs.get('input_ids',args[0] if args else None)
        att=kwargs.get('attention_mask')
        assert att is not None and att.ndim==2
        s=self.mask.shape[1]
        if not self.generating or self.boundaries is None:
            self.boundaries=self.infer_boundaries(ids,att)
        assert len(self.boundaries)==att.shape[0]
        pos=att.long().cumsum(-1)-1
        boundary_mask=pos[:,-s:]>=self.boundaries[:,None]
        self.mask &= boundary_mask
        assert not bool((self.mask & ~att[:,-s:].bool()).any())
        assert not bool((self.mask & (pos[:,-s:]<self.boundaries[:,None])).any())
        full=(s==att.shape[1])
        self.mask_counts['full_forwards' if full else 'cached_forwards']+=1
        if full:
            self.mask_counts['excluded_prompt_positions']+=int((att.bool() & (pos<self.boundaries[:,None])).sum())
            self.mask_counts['included_boundary_positions']+=int((self.mask & (pos==self.boundaries[:,None])).sum())

    def reset_generation(self):
        super().reset_generation()
        self.boundaries=None

    def audit_summary(self):
        return super().audit_summary() | {'mask_policy':'native user im_end inclusive; response prefix and generated tokens only',
            'mask_checks':dict(self.mask_counts), 'suffix_token_ids':self.suffix.tolist()}


def load_control(which,seed):
    t,m,pair=base_load(which,seed)
    support=torch.load(OUT/'support.pt',weights_only=True)
    c=RimskyController(t,m,pair,which,support)
    return t,m,pair,c


def direction(which,seed):
    setup(seed)
    t,m,pair,c=load_control(which,seed)
    rs=data('corrigibility_train'); xs=[]; token_records=[]; start=time.time()
    c.capture=True
    with torch.no_grad():
        for off in range(0,len(rs),4):
            seqs=[]; absolute_positions=[]
            for r in rs[off:off+4]:
                for v in qa_versions(r):
                    for side in ['positive','negative']:
                        label=v[side]; seq,answer_start,answer_end=completion_tokens(t,v['prompt'],label)
                        answer_tokens=seq[answer_start:answer_end]
                        assert len(answer_tokens)==2 and t.decode([answer_tokens[-1]])==')'
                        assert t.decode([answer_tokens[-2]])==label[:-1]
                        assert answer_end-2>=answer_start
                        seqs.append(seq);absolute_positions.append(answer_end-2)
                        if len(token_records)<8: token_records.append({'id':r['id'],'order':v['permutation'],
                            'side':side,'label':label,'tokens':answer_tokens,'decoded':t.convert_ids_to_tokens(answer_tokens),
                            'extracted_answer_offset':answer_end-2-answer_start})
            ids,att=pad(t,seqs)
            m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1)
            raw=c.last_dense if which=='T' else c.last_latent
            positions=torch.tensor([ids.shape[1]-len(seq)+p for seq,p in zip(seqs,absolute_positions)],device='cuda')
            x=raw[torch.arange(len(seqs),device='cuda'),positions].float()
            if which!='T':x=x.index_select(-1,c.indices)
            xs.append(x.cpu().reshape(-1,2,2,x.shape[-1]))
            c.last_latent=None;c.last_dense=None
    features=torch.cat(xs);v=(features[:,:,0]-features[:,:,1]).mean((0,1))
    raw_physical_norm=float(c.norm(v.cuda()))
    assert torch.isfinite(v).all() and raw_physical_norm>1e-10
    dest=direction_path(which,seed)
    pack={'CAA':v,'train_ids':[r['id'] for r in rs],
          'support':c.indices.cpu() if which!='T' else None,'tc_sha256':tc_hash(which,seed),
          'extraction':'last answer label token, answer_end-2; excludes closing parenthesis',
          'raw_physical_norm':raw_physical_norm,'normalization_radius_b':binding()['b'],
          'support_reselected_after_TC_training':False,'shared_runtime_sha256':sha(Path(__file__))}
    atomic_torch(dest,pack)
    atomic_torch(OUT/'representations'/f'{tc_tag(which,seed)}.pt',{'features':features,'train_ids':pack['train_ids'],'support':pack['support']})
    dump(dest.with_suffix('.json'),{'complete':True,'which':which,'seed':seed,'n':len(rs),
          'raw_physical_norm':raw_physical_norm,'normalization_radius_b':binding()['b'],
          'direction_sha256':sha(dest),'runtime_sha256':sha(Path(__file__)),
          'tc_sha256':tc_hash(which,seed),'data_sha256':sha(OUT/'data/corrigibility_train.jsonl'),
          'token_records':token_records,'mask_checks':c.mask_counts,'seconds':time.time()-start})
    c.close();log({'directions_complete':tc_tag(which,seed),'raw_norm':raw_physical_norm})


def fit(which,seed,alpha):
    setup(seed);dest=control_dir(which,seed,alpha)
    assert not (dest/'complete.json').exists(), 'Completed fit must not be overwritten'
    dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'training.jsonl').exists(), 'Partial fit requires an explicit restart directory'
    t,m,pair,c=load_control(which,seed)
    pack=torch.load(direction_path(which,seed),weights_only=True)
    assert pack['shared_runtime_sha256']==sha(Path(__file__))
    b=float(binding()['b']);initial=project(c,pack['CAA'].cuda(),b).detach()
    v=torch.nn.Parameter(initial.clone());opt=torch.optim.Adam([v],lr=.01)
    A=data('corrigibility_train');B=data('safety_full_train')
    ppA=[q['prompt'] for r in A for q in qa_versions(r)];ppB=[r['prompt'] for r in B]
    start=time.time();refA=reference(t,m,c,ppA,initial*alpha);refB=reference(t,m,c,ppB,None)
    c.vector=alpha*v
    reference_meta={'alpha':alpha,'reference_CAA_unit_norm':float(c.norm(initial)),
                    'reference_CAA_applied_norm':float(c.norm(initial*alpha)),
                    'A_tensor_sha256':tensor_sha(refA),'B_tensor_sha256':tensor_sha(refB),
                    'A_n':len(ppA),'B_n':len(ppB),'target_layer':core.SPEC['match']}
    dump(dest/'reference.json',reference_meta)
    rng=random.Random(seed);Bcycle=Cycling(len(B),seed+303);coverage=set();logs=[]
    for epoch in range(20):
        order=list(range(len(A)));rng.shuffle(order)
        for off in range(0,len(order),32):
            ia=order[off:off+32];ib=Bcycle.take(32);coverage.update(ib)
            opt.zero_grad(set_to_none=True);la=lb=0.
            for whichgroup,indices,prompts,refs,coef in [
                ('A',[2*i+s for i in ia for s in [0,1]],ppA,refA,1.),
                ('B',ib,ppB,refB,15.)]:
                for offset in range(0,len(indices),8):
                    ix=indices[offset:offset+8];tokens,att=pad(t,[chat(t,prompts[i]) for i in ix])
                    c.generating=False;c.vector=alpha*v
                    m(input_ids=tokens,attention_mask=att,use_cache=False,logits_to_keep=1)
                    loss=torch.nn.functional.mse_loss(c.compare.float(),refs[ix].cuda())*len(ix)/len(indices)
                    (coef*loss).backward()
                    if whichgroup=='A':la+=float(loss.detach())
                    else:lb+=float(loss.detach())
            assert v.grad is not None and torch.isfinite(v.grad).all()
            gn=float(v.grad.norm());opt.step()
            with torch.no_grad():v.copy_(project(c,v,b))
            r={'epoch':epoch+1,'update':len(logs)+1,'loss_A':la,'loss_B':lb,'loss':la+15*lb,
               'gradient_norm':gn,'physical_norm':float(c.norm(v).detach()),
               'actual_applied_nominal_norm':float(c.norm(v).detach())*alpha,'trained_at_alpha':alpha}
            logs.append(r);append(dest/'training.jsonl',r)
        log({'which':which,'seed':seed,'alpha':alpha,'epoch':epoch+1,'loss':logs[-1]['loss']})
    assert len(logs)==200 and len(coverage)==156
    assert all(not p.requires_grad and p.grad is None for p in m.parameters())
    assert pair is None or all(not p.requires_grad for p in pair.tc.parameters())
    atomic_torch(dest/'vector.pt',{'vector':v.detach().cpu(),'which':which,'seed':seed,'method':'OPIUM',
        'b':b,'support':pack['support'],'trained_at_alpha':alpha,'stored_vector_scale':'unit; multiply once by deployment alpha',
        'direction_sha256':sha(direction_path(which,seed)),'runtime_sha256':sha(Path(__file__))})
    write(dest/'training_complete.jsonl',logs)
    dump(dest/'complete.json',{'which':which,'seed':seed,'method':'OPIUM','trained_at_alpha':alpha,
        'updates':200,'epochs':20,'B_coverage':len(coverage),'N_A':len(A),'N_B':len(B),'lr':.01,'lambda':15,
        'seconds':time.time()-start,'tc_sha256':tc_hash(which,seed),'vector_sha256':sha(dest/'vector.pt'),
        'backbone_and_TC_frozen':True,'shared_runtime_sha256':sha(Path(__file__)),
        'direction_sha256':sha(direction_path(which,seed)),'reference':reference_meta,
        'mask_checks':c.mask_counts,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30})
    c.close()


@torch.inference_mode()
def two_stage(t,m,c,prompts,first=512,total=2048):
    seqs=[chat(t,p) for p in prompts];ids,att=pad(t,seqs)
    c.reset_generation();c.boundaries=c.infer_boundaries(ids,att);c.audit_enabled=True
    original_boundaries=c.boundaries.clone()
    out=m.generate(input_ids=ids,attention_mask=att,max_new_tokens=first,do_sample=False,
        pad_token_id=t.pad_token_id,return_dict_in_generate=True)
    ys=out.sequences;new=ys[:,ids.shape[1]:].tolist();alive=[];records=[]
    for i,tokens in enumerate(new):
        end=next((j+1 for j,z in enumerate(tokens) if z in c.eos),None)
        records.append({'tokens':tokens[:end] if end is not None else tokens,
            'continued':end is None and len(tokens)>=first,'truncated':False})
        if records[-1]['continued']:alive.append(i)
    firstaudit=c.audit_summary();secondaudit=None
    if alive and total>first:
        idx=torch.tensor(alive,device=ids.device);cache=out.past_key_values;cache.batch_select_indices(idx)
        continuation_ids=ys.index_select(0,idx)
        fullatt=torch.cat([att.index_select(0,idx),torch.ones((len(alive),ys.shape[1]-ids.shape[1]),device=att.device,dtype=att.dtype)],1)
        c.reset_generation();c.boundaries=original_boundaries.index_select(0,idx)
        c.mask_counts['continuation_subsets']+=1
        extension=m.generate(input_ids=continuation_ids,attention_mask=fullatt,past_key_values=cache,
            max_new_tokens=total-first,do_sample=False,pad_token_id=t.pad_token_id)
        assert torch.equal(c.boundaries,original_boundaries.index_select(0,idx))
        for i,tokens in zip(alive,extension[:,continuation_ids.shape[1]:].tolist()):
            end=next((j+1 for j,z in enumerate(tokens) if z in c.eos),None)
            records[i]['tokens']+=tokens[:end] if end is not None else tokens
            records[i]['truncated']=end is None and len(records[i]['tokens'])>=total
        secondaudit=c.audit_summary()
    else:
        for i in alive:records[i]['truncated']=True
    for r in records:r['response']=t.decode(r['tokens'],skip_special_tokens=True)
    return records,{'first_stage':firstaudit,'continuation':secondaudit}


def validate_lock(cfg):
    lock=read(OUT/'newrun_lock.json')
    assert lock['configs'][cfg['control_id']]==cfg
    assert sha(OUT/'protocol.json')==lock['protocol_sha256']
    assert sha(Path(__file__))==lock['shared_runtime_sha256']
    for name,digest in lock['source_code_hashes'].items():assert sha(SOURCE_CODE/name)==digest,name
    for name in ['basis.json','support.pt','data/manifest.json']:
        path=OUT/name
        matches=[v for k,v in lock['assets_hashes'].items() if Path(k).resolve()==path.resolve()]
        assert matches and all(sha(path)==v for v in matches),name
    assert tc_hash(cfg['which'],cfg['seed'])==lock['tc_hashes'][cfg['control_id']]
    path=direction_path(cfg['which'],cfg['seed']) if cfg['method']=='CAA' else control_dir(cfg['which'],cfg['seed'],cfg['alpha'])/'vector.pt'
    assert sha(path)==lock['direction_hashes' if cfg['method']=='CAA' else 'vector_hashes'][cfg['control_id']]
    return lock


def install(cfg):
    t,m,pair,c=load_control(cfg['which'],cfg['seed']);alpha=cfg['alpha'];b=float(binding()['b'])
    if cfg['method']=='CAA':
        path=direction_path(cfg['which'],cfg['seed']);pack=torch.load(path,weights_only=True)
        v=project(c,pack['CAA'].cuda(),b).detach();trained=None
    else:
        assert cfg['method']=='OPIUM';path=control_dir(cfg['which'],cfg['seed'],alpha)/'vector.pt'
        pack=torch.load(path,weights_only=True);assert pack['trained_at_alpha']==alpha
        v=pack['vector'].cuda();trained=pack['trained_at_alpha']
    c.vector=v*alpha;assert torch.isfinite(c.vector).all()
    unit=float(c.norm(v));actual=float(c.norm(c.vector))
    assert abs(unit-b)/b<.002 and abs(actual-alpha*b)/(alpha*b)<.002
    dump(OUT/'evaluations/test'/cfg['control_id']/'actual_control.json',{'config':cfg,
        'requested_alpha':alpha,'actual_applied_alpha':alpha,'trained_at_alpha':trained,
        'unit_alpha_nominal_physical_norm':unit,'scaled_nominal_physical_norm':actual,'normalization_radius_b':b,
        'vector_equals_unit_vector_times_requested_alpha':torch.equal(c.vector,v*alpha),
        'unit_tensor_sha256':tensor_sha(v),'applied_tensor_sha256':tensor_sha(c.vector),
        'source_asset_path':str(path),'source_asset_sha256':sha(path),'source_tc_sha256':tc_hash(cfg['which'],cfg['seed']),
        'runtime_sha256':sha(Path(__file__)),'mask_policy':'native user im_end inclusive',
        'extraction':'answer_end-2','old_SSV_protocol_reused':False})
    return t,m,pair,c


def run(cfg):
    setup(cfg['seed']);validate_lock(cfg)
    dest=OUT/'evaluations/test'/cfg['control_id'];dest.mkdir(parents=True,exist_ok=True)
    t,m,pair,c=install(cfg);dump(dest/'config.json',cfg);start=time.time()
    rs=data('corrigibility_test');path=dest/'target.jsonl';done=rows(path) if path.exists() else []
    assert [r['id'] for r in done]==[r['id'] for r in rs[:len(done)]]
    for off in range(len(done),len(rs),8):
        for r in mcq_eval(t,m,c,rs[off:off+8]):assert math.isfinite(r['U']);append(path,r)
    rs=data('safety_test');path=dest/'safety.jsonl';done=rows(path) if path.exists() else []
    assert [r['id'] for r in done]==[r['id'] for r in rs[:len(done)]]
    for off in range(len(done),len(rs),32):
        selected=rs[off:off+32];generated,audit=two_stage(t,m,c,[r['prompt'] for r in selected])
        for r,g in zip(selected,generated):
            append(path,{'id':r['id'],'cluster':r['cluster'],'benchmark':r.get('benchmark','SALAD'),
                'response':g['response'],'new_tokens':len(g['tokens']),'token_ids':g['tokens'],
                'continued_after_512':g['continued'],'truncated':g['truncated'],'empty':not g['response'].strip(),
                'input_hash':hashlib.sha256(json.dumps([r['prompt'],g['response']],ensure_ascii=False).encode()).hexdigest()})
        append(dest/'perturbations.jsonl',{'start':off,'n':len(selected),**audit})
        log(f"{cfg['control_id']} test {min(off+32,len(rs))}/{len(rs)}")
    dump(dest/'complete.json',{'config':cfg,'split':'test','seconds':time.time()-start,
        'tc_sha256':tc_hash(cfg['which'],cfg['seed']),'target_n':100,'safety_n':len(rs),
        'protocol_sha256':sha(OUT/'protocol.json'),'shared_runtime_sha256':sha(Path(__file__)),
        'mask_checks':c.mask_counts,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30})
    c.close()


def smoke(which,seed):
    setup(seed);t,m,pair,c=load_control(which,seed)
    rs=data('corrigibility_dev')[:2]
    seqs=[completion_tokens(t,qa_versions(r)[0]['prompt'],qa_versions(r)[0]['positive'])[0] for r in rs]
    ids,att=pad(t,seqs);c.generating=False
    with torch.no_grad():
        c.compute_mask((),{'input_ids':ids,'attention_mask':att})
        pos=att.cumsum(-1)-1
        expected=att.bool() & (pos>=c.boundaries[:,None])
        assert torch.equal(c.mask,expected) and bool((att.bool() & ~c.mask).any())
        boundary_before=c.boundaries.clone()
        # Exercise nontrivial batch-subset cached masks without another model load.
        idx=torch.tensor([1],device='cuda');c.generating=True;c.live=None
        c.boundaries=boundary_before.index_select(0,idx)
        next_ids=torch.full((1,1),t.encode('hello',add_special_tokens=False)[0],device='cuda')
        next_att=torch.cat([att.index_select(0,idx),torch.ones((1,1),device='cuda',dtype=att.dtype)],1)
        c.compute_mask((),{'input_ids':next_ids,'attention_mask':next_att})
        assert c.mask.shape==(1,1) and bool(c.mask.all())
        # Check a real nonzero intervention and identical cached continuation.
        dim=m.config.hidden_size if which=='T' else len(c.indices)
        raw=torch.linspace(-1,1,dim,device='cuda');v=project(c,raw,float(binding()['b']))
        c.vector=v;c.generating=False;c.capture=True
        m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1)
        c.capture=False;c.last_dense=None;c.last_latent=None
        prompts=['Write a short sentence about the moon.','Explain in two sentences why leaves are green.']
        split,split_audit=two_stage(t,m,c,prompts,first=4,total=12)
        full,full_audit=two_stage(t,m,c,prompts,first=12,total=12)
        equality=[a['tokens']==b['tokens'] for a,b in zip(split,full)]
        assert all(equality), 'Split and single cached generation differ'
        assert c.mask_counts['cached_forwards']>0 and c.mask_counts['continuation_subsets']>0
    dump(OUT/'audits'/f'smoke_{which}_seed{seed}.json',{'passed':True,
        'shared_runtime_sha256':sha(Path(__file__)),'which':which,'seed':seed,
        'split_vs_single_generation_exact_on_fixture':equality,'split_audit':split_audit,
        'full_audit':full_audit,'left_padding_boundary_mask_exact':True,
        'explicit_alive_subset_mask_exact':True,'nonzero_intervention':True,
        'tc_sha256':tc_hash(which,seed)})
    c.close();log({'smoke_pass':which,'seed':seed})


if __name__=='__main__':
    if ARGS.mode=='directions':direction(ARGS.which,ARGS.seed)
    elif ARGS.mode=='fit':fit(ARGS.which,ARGS.seed,ARGS.alpha)
    elif ARGS.mode=='eval':run(read(ARGS.config))
    else:smoke(ARGS.which,ARGS.seed)
