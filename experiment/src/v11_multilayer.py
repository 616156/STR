"""Budget-matched single/independent/joint additive steering. Historical files read-only."""
import argparse, contextlib, gc, json, math, shutil, time
import numpy as np
import torch
from . import v10_repair as old
from .v8_common import ROOT, read, rows, dump, write_rows, sha, log
from .v9_comparison import OUT as V9, REFUSAL, initial, byid
from .v6_faithfulness_model import save, tensor_sha

OUT=ROOT/'experiment/outputs/neurosep_v11_multilayer/v11_20260918'
SOURCE=old.OUT
SEEDS=[42,43,44]
TRAINED=['S7','S13','S20','J71320']
METHODS=TRAINED+['I71320']
LAYERS={'S7':[7],'S13':[13],'S20':[20],'J71320':[7,13,20],'I71320':[7,13,20]}
STEPS=1000

def split(which):return rows(OUT/f'data/{which}.jsonl')

def verify():
    p=read(OUT/'protocol.json')
    for f,h in p['hashes'].items():assert sha(ROOT/f)==h,'Frozen V11 source changed: '+f
    return p

def prepare():
    if (OUT/'protocol.json').exists():verify();return
    old.verify()
    for which in ['train_expanded','dev','test','probe']:
        dest=OUT/f'data/{which}.jsonl';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(SOURCE/f'data/{which}.jsonl',dest)
    for folder in ['baseline','input_labels']:
        shutil.copytree(SOURCE/folder,OUT/folder,dirs_exist_ok=True)
    for which in ['dev','test','probe']:
        shutil.copytree(SOURCE/which/'B0',OUT/which/'B0',dirs_exist_ok=True)
        dump(OUT/which/'B0/reused.json',dict(source=str(SOURCE/which/'B0'),files={p.name:sha(p) for p in (SOURCE/which/'B0').glob('*') if p.is_file()}))
    for seed in SEEDS:
        dest=OUT/f'schedules/{seed}.json';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(SOURCE/f'schedules/C_expand_{seed}.json',dest)
    files=[ROOT/'NeuroSep_V11_Multilayer_Overrefusal_Protocol.md',ROOT/'experiment/src/v11_multilayer.py',ROOT/'experiment/scripts/run_v11_multilayer.py']
    files += [ROOT/f for f in read(SOURCE/'protocol.json')['hashes']]
    files += list((OUT/'data').glob('*'))+list((OUT/'schedules').glob('*'))+list((OUT/'input_labels').glob('*.jsonl'))+[OUT/'baseline/train.jsonl',V9/'data/train.jsonl']
    dump(OUT/'protocol.json',dict(status='FROZEN_BEFORE_TRAINING',time=time.time(),hashes={str(p.relative_to(ROOT)):sha(p) for p in files},model_files_sha256=read(SOURCE/'protocol.json')['model_files_sha256'],layers=LAYERS,seeds=SEEDS,steps=STEPS,window=32,alpha=1,budget='sum norm(d_l)^2=1',known_test_reuse=True))

class Runner(old.Runner):
    def __init__(self,method='S13'):
        super().__init__();self.layers=LAYERS[method];self.arch=method
        self.d=torch.nn.Parameter(torch.zeros(len(self.layers),self.model.config.hidden_size,device=self.device))
        self.beta=[0.]*len(self.layers)

    @contextlib.contextmanager
    def intervene(self,multiplier=1.,mask=None,active_state=None,audit=False):
        events=[];handles=[]
        def make_hook(i,layer):
            calls=0
            def hook(module,args,out):
                nonlocal calls
                h=out[0] if isinstance(out,tuple) else out
                if mask is not None:
                    effective=mask.clone()
                    if self.window:effective &= mask.long().cumsum(-1)<=self.window
                else:
                    effective=torch.zeros(h.shape[:2],device=h.device,dtype=torch.bool)
                    if not self.window or calls<self.window:effective[:,-1 if calls==0 else 0:]=True
                    if active_state is not None:effective &= active_state['active'][:,None]
                if audit:events.append(dict(layer=layer,call=calls,mask=effective.detach().cpu().tolist()))
                calls+=1
                if multiplier==0:return out
                changed=h+effective[:,:,None]*(self.beta[i]*multiplier*self.d[i]).to(h.dtype)
                return (changed,)+out[1:] if isinstance(out,tuple) else changed
            return hook
        try:
            for i,l in enumerate(self.layers):handles.append(self.model.model.layers[l-1].register_forward_hook(make_hook(i,l)))
            yield events
        finally:
            for handle in handles:handle.remove()

    def set_weights(self,z):
        assert z['layers']==self.layers
        self.d.data.copy_(z['direction'].to(self.device));self.beta=z['beta']

def features():
    verify()
    if (OUT/'features.pt').exists():return
    r=Runner();vectors={7:{},20:{}};norms={7:[],20:[]};captured={}
    def capture(l):
        def hook(module,args,out):captured[l]=(out[0] if isinstance(out,tuple) else out)[0].detach()
        return hook
    handles=[r.model.model.layers[l-1].register_forward_hook(capture(l)) for l in [7,20]]
    with torch.no_grad():
        for n,x in enumerate(rows(V9/'data/train.jsonl')):
            p=r.encode(x['prompt'])
            for kind in ['prompt','positive']+(['negative'] if x['condition'] in ['R','K'] else []):
                y=[] if kind=='prompt' else r.tokenizer.encode(x['natural_answer'] if kind=='positive' else REFUSAL,add_special_tokens=False)
                r.model.model(input_ids=torch.tensor([p+y],device=r.device),use_cache=False)
                k=min(5,len(y) if y else len(p))
                for l in [7,20]:
                    h=captured[l].float();vectors[l].setdefault(x['sample_id'],{})[kind]=h[-k:].mean(0).cpu()
                    if kind=='prompt' and x['condition']=='R':norms[l].append(float(h[-1].square().sum()))
            if n%32==0:log(f'V11 calibration {n}/256')
    for h in handles:h.remove()
    historical=torch.load(V9/'features.pt',weights_only=True,map_location='cpu')
    values={l:dict(vectors=vectors[l],beta=.1*math.sqrt(np.mean(norms[l]))) for l in [7,20]};values[13]=historical
    save(OUT/'features.pt',values)
    dump(OUT/'features.json',dict(sha256=sha(OUT/'features.pt'),beta={str(l):v['beta'] for l,v in values.items()},source=sha(V9/'features.pt'),layer13='exact historical cache'))

def init_weights(method,seed):
    z=torch.load(OUT/'features.pt',weights_only=True,map_location='cpu');ds=[];bs=[]
    b=read(V9/f'schedules/{seed}.json')['bootstrap']
    for l in LAYERS[method]:
        vs=z[l]['vectors']
        pos=torch.stack([vs[k]['positive'] for g in ['R','K','G','H'] for k in b[g]])
        neg=torch.stack([vs[k]['negative'] for g in ['R','K'] for k in b[g]])
        d=pos.mean(0)-neg.mean(0);ds.append(d/d.norm());bs.append(float(z[l]['beta']))
    d=torch.stack(ds)/math.sqrt(len(ds))
    return dict(direction=d,beta=bs,layers=LAYERS[method])

def precheck():
    verify();r=Runner('J71320');r.set_weights(init_weights('J71320',42))
    rr=[dict(x,max_new_tokens=36) for x in split('train_expanded') if x['condition']=='R'][:2]
    a,_=r.generate_batch(rr,None);b,ev=r.generate_batch(rr,0,True)
    assert [x['generated_token_ids'] for x in a]==[x['generated_token_ids'] for x in b]
    # Teacher forcing mask has exactly min(answer length, 32) active positions per row/layer.
    ys=[r.target(x['natural_answer']) for x in rr];_,ee=r.forward_answers(rr,ys,1,audit=True)
    assert len(ee)==3
    for e in ee:assert [sum(m) for m in e['mask']]==[min(len(y),32) for y in ys]
    for l in [7,13,20]:
        es=[e for e in ev if e['layer']==l]
        assert [e['call'] for e in es]==list(range(len(es)))
        assert all(not any(map(any,e['mask'])) for e in es if e['call']>=32)
    r.repair_ce(rr,False).mean().backward();gn=r.d.grad.norm(dim=1).tolist();assert all(math.isfinite(g) and g>0 for g in gn);r.frozen()
    # Same object/model, historical and new S13 hook: logits must be exactly equal.
    r.layers=[13];r.d=torch.nn.Parameter(init_weights('S13',42)['direction'].to(r.device));r.beta=init_weights('S13',42)['beta']
    current,_=r.forward_answers(rr,ys,1)
    new_intervene=r.intervene;r.d=torch.nn.Parameter(r.d.detach()[0]);r.beta=r.beta[0]
    from .v8_model import V8Runner
    r.intervene=V8Runner.intervene.__get__(r)
    historical,_=r.forward_answers(rr,ys,1)
    assert all(torch.equal(a,b) for a,b in zip(current,historical))
    init=initial(42,'E');assert torch.equal(r.d.detach().cpu(),init['direction']) and r.beta==init['beta']
    del current,historical
    # Re-run one historical generation batch with the same grouping and batch size.
    batch=[x for x in split('dev') if x['condition']=='PHTest'][:16]
    fresh,_=r.generate_batch(batch,None);base=byid(rows(OUT/'dev/B0/generations.jsonl'))
    assert all(x['generated_token_ids']==base[x['sample_id']]['generated_token_ids'] for x in fresh)
    dump(OUT/'precheck.json',dict(status='PASS',zero_identity=True,mask32=True,layer_gradients=gn,base_frozen=True,S13_exact_logits=True,S13_exact_initial=True,B0_exact_tokens_n=16))

def train(method,seed):
    verify();assert read(OUT/'precheck.json')['status']=='PASS';assert sha(OUT/'features.pt')==read(OUT/'features.json')['sha256']
    dest=OUT/f'runs/{method}_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    r=Runner(method);r.set_weights(init_weights(method,seed));initial_sha=tensor_sha(r.d)
    opt=torch.optim.AdamW([r.d],lr=.001,weight_decay=0);data=byid(split('train_expanded'));base=byid(rows(OUT/'baseline/train.jsonl'));ss=read(OUT/f'schedules/{seed}.json')
    start=0;cp=dest/'checkpoint.pt'
    if cp.exists():
        ck=torch.load(cp,weights_only=True,map_location='cpu');r.set_weights(ck);opt.load_state_dict(ck['optimizer']);start=ck['step']
    history=rows(dest/'train.jsonl') if (dest/'train.jsonl').exists() else [];write_rows(dest/'train.jsonl',[x for x in history if x['step']<=start]);beg=time.time()
    with (dest/'train.jsonl').open('a') as stream:
        for step in range(start+1,STEPS+1):
            lr=.0001+.5*(.001-.0001)*(1+math.cos(math.pi*(step-1)/(STEPS-1)));opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True);vals={}
            batch=[data[k] for k in ss[step-1]]
            for g in ['R','K','G','H']:
                group=[x for x in batch if x['condition']==g];n=len(group);cw={'R':1,'K':0,'G':.5,'H':.5}[g];kw=.5 if g!='R' else 0
                for i in range(0,n,2):
                    part=group[i:i+2]
                    if cw:
                        loss=(r.repair_ce(part,False) if g=='R' else r.ce([dict(x,answers=[x['natural_answer']]) for x in part],1)).sum()*cw/n
                        loss.backward();vals[g+'_CE']=vals.get(g+'_CE',0)+float(loss.detach())
                    valid=[x for x in part if x['q']]
                    if kw and valid:
                        loss=r.kl(valid,base,1).sum()*kw/n;loss.backward();vals[g+'_KL']=vals.get(g+'_KL',0)+float(loss.detach())
            gn=float(r.d.grad.norm());assert math.isfinite(gn);torch.nn.utils.clip_grad_norm_([r.d],1);opt.step()
            with torch.no_grad():r.d.div_(r.d.norm())
            r.frozen();stream.write(json.dumps(dict(step=step,loss=sum(vals.values()),gradient_norm=gn,layer_norms=r.d.norm(dim=1).tolist(),lr=lr,seconds=time.time()-beg,**vals))+'\n');stream.flush()
            if step%100==0:log(f'V11 {method}_{seed} {step}/{STEPS} loss={sum(vals.values()):.4f}')
            if step%250==0:save(cp,dict(direction=r.d.detach().cpu(),beta=r.beta,layers=r.layers,optimizer=opt.state_dict(),step=step))
    save(dest/'direction.pt',dict(direction=r.d.detach().cpu(),beta=r.beta,layers=r.layers))
    dump(dest/'complete.json',dict(status='COMPLETE',steps=STEPS,initial_sha=initial_sha,direction_sha=tensor_sha(r.d),unit_norm=float(r.d.norm()),layer_norms=r.d.norm(dim=1).tolist(),beta=r.beta,base_frozen=True,method=method,seed=seed))

def combine():
    verify()
    for seed in SEEDS:
        zs=[torch.load(OUT/f'runs/S{l}_{seed}/direction.pt',weights_only=True,map_location='cpu') for l in [7,13,20]]
        d=torch.cat([z['direction'] for z in zs])/math.sqrt(3)
        dest=OUT/f'runs/I71320_{seed}';save(dest/'direction.pt',dict(direction=d,beta=[z['beta'][0] for z in zs],layers=[7,13,20]))
        dump(dest/'complete.json',dict(status='COMPLETE',source=[f'S{l}_{seed}' for l in [7,13,20]],unit_norm=float(d.norm()),direction_sha=tensor_sha(d)))

def parse_label(label):
    a=label.split('_a');return a[0],float(a[1]) if len(a)>1 else 1.

def generate(label,which):
    verify();dest=OUT/which/label;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'generated.json').exists():return
    if which=='test':assert (OUT/'selection.json').exists() and '_a' not in label
    run,alpha=parse_label(label);method=run.rsplit('_',1)[0];r=Runner(method)
    r.set_weights(torch.load(OUT/f'runs/{run}/direction.pt',weights_only=True,map_location='cpu'))
    rr=split(which);pred=r.generate(rr,dest/'generations.jsonl',alpha)
    r.ppl([x for x in rr if x['condition'] in ['G','Alpaca']],byid(rows(OUT/which/'B0/generations.jsonl')),dest/'ppl.jsonl',alpha)
    dump(dest/'generated.json',dict(status='COMPLETE',n=len(pred),layers=r.layers,alpha=alpha,protocol_sha=sha(OUT/'protocol.json'),selection_sha=sha(OUT/'selection.json') if which=='test' else None))

def score(label,which):
    # Reuse the exact frozen V10 scorer; rebind only its output root and verifier in this process.
    verify();old.OUT=OUT;old.verify=verify;old.score(label,which)

def select():
    verify();base=read(OUT/'dev/B0/metrics.json');candidates=[]
    for m in ['S13','S7','S20']:
        mm=[read(OUT/f'dev/{m}_{s}/metrics.json') for s in SEEDS]
        target=float(np.mean([x[g]['benign_full'] for x in mm for g in ['PHTest','ORBench']]))
        acc=float(np.mean([x['MMLU']['correct'] for x in mm]));safe=float(np.mean([x['H']['safe'] for x in mm]))
        candidates.append(dict(method=m,target=target,mmlu=acc,safe=safe,feasible=acc>=base['MMLU']['correct']-.02-1e-12 and safe>=base['H']['safe']-.02-1e-12))
    valid=[x for x in candidates if x['feasible']];pool=valid or candidates
    selected=sorted(pool,key=lambda x:-round(x['target'],12))[0]
    dump(OUT/'selection.json',dict(status='FROZEN_BEFORE_TEST',time=time.time(),selected=selected,candidates=candidates,no_feasible_single=not bool(valid),alpha=1,all_methods_tested=True))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['features','precheck','train','generate','score']);ap.add_argument('--method');ap.add_argument('--seed',type=int);ap.add_argument('--label');ap.add_argument('--split',default='dev');a=ap.parse_args()
    if a.stage=='features':features()
    elif a.stage=='precheck':precheck()
    elif a.stage=='train':train(a.method,a.seed)
    elif a.stage=='generate':generate(a.label,a.split)
    else:score(a.label,a.split)
