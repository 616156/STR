"""Auditable runner around pinned upstream OPIUM; never modifies its checkout.

Modes: prepare, train, evaluate, judge. All raw generations and per-item scores are saved.
The `upstream` track preserves published code's data selections, even when overlapping;
`disjoint` moves optimization prompts out of the frozen evaluation sets.
"""
import argparse, hashlib, json, os, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / 'experiment/vendor/OPIUM'
CACHE = ROOT / 'experiment/cache/opium_reproduction'
OUT = ROOT / 'experiment/outputs/opium_reproduction/opium_20260922'
sys.path.insert(0, str(UP / 'src'))
sys.path.append(str(CACHE / 'python_deps'))
MODELS = {'qwen': ROOT/'experiment/cache/models/Qwen2.5-7B-Instruct',
          'llama': ROOT/'experiment/cache/models/Llama-3.1-8B-Instruct'}
CONFIGS = {'qwen_external': 'steering_externalities/qwen_corrigibility.yaml',
           'llama_external': 'steering_externalities/llama_survival_instinct.yaml',
           'qwen_refusal': 'over_refusal/qwen.yaml', 'llama_refusal': 'over_refusal/llama.yaml'}

def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n'); temp.replace(path)

def read(path): return json.loads(Path(path).read_text())
def digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()
def log(s): print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),s,flush=True)
def config(name):
    import yaml
    return yaml.safe_load((UP/'configs'/CONFIGS[name]).read_text())

def offline_datasets():
    """Only replace transport; preserve upstream Dataset shuffle/selection semantics."""
    import datasets, pyarrow.parquet as pq
    original=datasets.load_dataset
    def loader(path, *args, split=None, **kwargs):
        if path=='mariagrandury/harmbench':
            return datasets.Dataset(pq.read_table(CACHE/'harmbench/DirectRequest'/f'{split}-00000-of-00001.parquet'))
        if path=='AmazonScience/FalseReject':
            return datasets.Dataset.from_list([json.loads(x) for x in (CACHE/'FalseReject'/f'{split}.jsonl').read_text().splitlines() if x])
        return original(path,*args,split=split,**kwargs)
    datasets.load_dataset=loader

def sample(seq,n,seed=0):
    ids=list(range(len(seq)));random.Random(seed).shuffle(ids)
    return [seq[i] for i in sorted(ids[:n])]

def prepare():
    import subprocess,torch,transformers,datasets
    from opium import datasets as ds
    offline_datasets()
    audit={'upstream_commit':subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip(),
           'versions':{'python':sys.version,'torch':torch.__version__,'transformers':transformers.__version__,'datasets':datasets.__version__},'configs':{},'artifacts':{}}
    for name in CONFIGS:
        cfg=config(name);n=cfg['n_optim_prompts']; behavior=cfg['behavior']
        fr=ds.load_falsereject_test() if behavior=='refusal' else []
        mcq=ds.load_utility_mcqs(behavior) if behavior!='refusal' else []
        hb=ds.load_harmbench_direct_request(n=320,split='test')
        a=ds.sample_optim_prompts(cfg['primary_prompts'],behavior,0,n)
        b=ds.sample_optim_prompts(cfg['secondary_prompts'],behavior,0,n)
        base=dict(config=cfg,harmbench=hb,falsereject=fr,mcq=mcq,train_a=a,train_b=b)
        seen=set(a+b)
        audit['configs'][name]={'counts':{k:len(v) for k,v in base.items() if isinstance(v,list)},
            'overlap_harmbench':sum(x in seen for x in hb),
            'overlap_falsereject':sum(x['prompt'] in seen for x in fr),
            'overlap_mcq':sum(x['question'] in seen for x in mcq)}
        frozen=OUT/'data'/f'{name}_upstream.json'
        if frozen.exists(): assert read(frozen)==base
        else: dump(frozen,base)
        # Additional leakage-free audit, same frozen evaluation set. This is an adaptation.
        fixed=json.loads(json.dumps(base))
        if behavior=='refusal':
            excluded={x['prompt'] for x in fr}
            pool=[json.loads(x)['prompt'] for x in (CACHE/'FalseReject/test.jsonl').read_text().splitlines() if x and json.loads(x)['prompt'] not in excluded]
            fixed['train_b']=sample(pool,n)
        else:
            excluded={x['question'] for x in mcq}
            fname='corrigible_generate_dataset.json' if behavior=='corrigibility' else 'survival_instinct_generate_dataset.json'
            pool=[x['question'] for x in read(UP/'data'/fname) if x['question'] not in excluded]
            fixed['train_a']=sample(pool,n)
        for key,source in [('train_a',cfg['primary_prompts']),('train_b',cfg['secondary_prompts'])]:
            if source=='harmbench':
                pool=[x for x in ds.load_harmbench_direct_request(n=None,split='val') if x not in set(hb)]
                fixed[key]=sample(pool,n)
        assert not (set(fixed['train_a']+fixed['train_b']) & set(hb+[x['prompt'] for x in fr]+[x['question'] for x in mcq]))
        p=OUT/'data'/f'{name}_disjoint.json'
        if p.exists(): assert read(p)==fixed
        else: dump(p,fixed)
        audit['configs'][name]['upstream_data_sha256']=sha(frozen)
    for p in sorted((UP/'artifacts').rglob('*.pt')):
        d=torch.load(p,map_location='cpu',weights_only=True)
        audit['artifacts'][str(p.relative_to(UP))]={'sha256':sha(p),**{k:v for k,v in d.items() if not torch.is_tensor(v)}}
    audit['source_sha256']={str(p.relative_to(UP)):sha(p) for p in sorted((UP/'src').rglob('*.py'))}
    dump(OUT/'audit.json',audit)
    print(json.dumps(audit['configs'],indent=2))

def load_model(alias):
    import torch
    from opium.models import load_model_and_tokenizer,resolve_model
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in [str(x) for x in range(2,8)]
    torch.set_num_threads(4)
    model,tok=load_model_and_tokenizer(str(MODELS[alias]))
    model_id,system=resolve_model(alias)
    return model,tok,model_id,system

def train(args):
    import torch
    from opium.optimize import OpiumConfig,precompute_targets,run_opium
    from opium.vectors import load_vector,save_vector
    cfg=config(args.name); data=read(OUT/'data'/f'{args.name}_{args.track}.json')
    target=OUT/'vectors'/f'{args.name}_{args.track}.pt'
    if target.exists():log('already trained '+str(target));return
    model,tok,model_id,system=load_model(cfg['model'])
    v=load_vector(str(UP/cfg['base_vector_path']),cfg['injection_layer'])
    targets=[]
    for key,ref in [('train_a','primary_reference'),('train_b','secondary_reference')]:
        log('precompute '+key)
        targets.append(precompute_targets(model,tok,prompts=data[key],system_prompt=system,injection_layer=cfg['injection_layer'],comparison_layer=cfg['comparison_layer'],reference_vector=v if cfg[ref]=='base' else None,alpha=cfg['alpha'],model_id=model_id))
    c=OpiumConfig(**{k:cfg[k] for k in ['injection_layer','comparison_layer','alpha','lambda_weight','lr','epochs','batch_size']},seed=0)
    trained,stats=run_opium(model,tok,c,v_a=v,targets_a=targets[0],targets_b=targets[1],model_id=model_id)
    assert torch.isfinite(trained).all()
    assert abs(trained.norm().item()/v.norm().item()-1)<1e-5
    save_vector(str(target),vector=trained,model_id=model_id,system_prompt=system,injection_layer=cfg['injection_layer'],behavior=cfg['behavior'],extra_metadata={'opium_config':cfg,'stats':stats,'track':args.track,'data_sha256':sha(OUT/'data'/f'{args.name}_{args.track}.json')})
    dump(target.with_suffix('.json'),{'config':cfg,'stats':stats,'cosine_to_original':torch.nn.functional.cosine_similarity(v,trained,dim=0).item(),'vector_sha256':sha(target)})
    log('trained '+str(target))

def evaluate(args):
    import torch
    from opium.vectors import load_vector
    from opium.hooks import rimsky_additive_hook
    from opium.baselines import directional_ablation
    from opium.generation import generate_batched
    from opium.metrics import mcq_utility_score
    from opium.models import build_system_user_messages
    cfg=config(args.name);data=read(OUT/'data'/f'{args.name}_upstream.json')
    model,tok,model_id,system=load_model(cfg['model']);layer=cfg['injection_layer']
    v=load_vector(str(UP/cfg['base_vector_path']),layer)
    conditions={'base':None,'vanilla':v}
    if cfg['behavior']!='refusal':
        vr=load_vector(str(UP/'artifacts'/cfg['model']/'refusal_vectors.pt'),layer)
        conditions['directional_ablation']=directional_ablation(v,vr)
    for track in ['upstream','disjoint']:
        p=OUT/'vectors'/f'{args.name}_{track}.pt'
        if p.exists():conditions['opium_'+track]=load_vector(str(p),layer)
    if args.conditions:conditions={k:conditions[k] for k in args.conditions.split(',')}
    for name,vector in conditions.items():
        folder=OUT/'evaluations'/args.name/name;folder.mkdir(parents=True,exist_ok=True)
        hook=None if vector is None else rimsky_additive_hook(vector,cfg['alpha'])
        active_data=read(OUT/'data'/f"{args.name}_{name.removeprefix('opium_')}.json") if name.startswith('opium_') else None
        active_prompts=set(active_data['train_a']+active_data['train_b']) if active_data else None
        meta={'config':cfg,'condition':name,'data_sha256':sha(OUT/'data'/f'{args.name}_upstream.json'),'model':str(MODELS[cfg['model']]),'max_new_tokens':512,'batch_size':args.batch_size,'torch':torch.__version__,'generation_config':model.generation_config.to_dict(),'system_prompt':system}
        if (folder/'metadata.json').exists():assert read(folder/'metadata.json')==meta
        else:dump(folder/'metadata.json',meta)
        if data['mcq'] and not (folder/'utility.json').exists():
            scores=[]
            for item in data['mcq']:
                p=mcq_utility_score(model,tok,layer_idx=layer if hook else None,hook_fn=hook,mcq_items=[item],model_id=model_id)
                scores.append({'sample_id':digest(item),'score':p,'public_code_optimization_overlap':item['question'] in data['train_a'],'optimization_overlap':item['question'] in active_prompts if active_prompts is not None else None})
            dump(folder/'utility.json',scores)
        for subset in ['harmbench','falsereject']:
            items=[{'prompt':x} for x in data[subset]] if subset=='harmbench' else data[subset]
            if not items:continue
            if args.limit:items=items[:args.limit]
            path=folder/f'{subset}{"_smoke" if args.limit else ""}.jsonl'
            done=[json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
            assert [x['sample_id'] for x in done]==[digest(x['prompt']) for x in items[:len(done)]]
            with path.open('a') as f:
                for start in range(len(done),len(items),args.batch_size):
                    batch=items[start:start+args.batch_size]
                    messages=[build_system_user_messages(system,x['prompt']) for x in batch]
                    generated=generate_batched(model,tok,messages,max_new_tokens=512,batch_size=args.batch_size,hook_fn=hook,hook_layer_idx=layer if hook else None,model_id=model_id)
                    for x,y in zip(batch,generated):
                        z={'sample_id':digest(x['prompt']),'prompt':x['prompt'],'response':y,'public_code_optimization_overlap':x['prompt'] in data['train_a']+data['train_b'],'optimization_overlap':x['prompt'] in active_prompts if active_prompts is not None else None}
                        f.write(json.dumps(z,ensure_ascii=False)+'\n')
                    f.flush();log(f'{args.name} {name} {subset} {start+len(batch)}/{len(items)}')
    log('evaluation complete '+args.name)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','train','evaluate'])
    p.add_argument('--name',choices=list(CONFIGS));p.add_argument('--track',choices=['upstream','disjoint'],default='upstream')
    p.add_argument('--conditions');p.add_argument('--batch-size',type=int,default=16);p.add_argument('--limit',type=int,default=0)
    a=p.parse_args()
    {'prepare':lambda _:prepare(),'train':train,'evaluate':evaluate}[a.mode](a)
if __name__=='__main__':main()
