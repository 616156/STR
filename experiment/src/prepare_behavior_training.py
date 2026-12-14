"""Cache pilot references; no confirmatory test allocation or access."""
import argparse,json,time,hashlib,platform
from pathlib import Path
import numpy as np
import torch,yaml
from .behavior_training_model import BehaviorTrainingRunner
from .behavior_training_data import task_prompt,load_training_splits,general_texts
from .behavior_losses import structure_tokens,option_distribution
from .trainable_sae_subset import TrainableSAESubset
from .sae_metrics import score,paired
from .rank_sae_features import dump
from .behavior_run_guards import check_protocol_gate,ensure_preparation_compatible

def log(text):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),text,flush=True)

def generate(runner,samples,cfg,kind='minimal',control=None,variants=None):
    rows=[];batch=cfg['generation']['batch_size']
    for start in range(0,len(samples),batch):
        subset=samples[start:start+batch]
        prompts=[task_prompt(s,cfg,kind,variants[start+i] if variants is not None else 0) for i,s in enumerate(subset)]
        for s,p,r in zip(subset,prompts,runner.generate_records(prompts,control)):
            rows.append(dict(sample_id=s.id,prompt=p,**r,**score(r['answer_text'],s.answer,r['truncated'])))
    return rows

def capture_ids(runner,ids):
    states=[]
    def hook(m,i,o):states.append((o[0] if isinstance(o,tuple) else o).detach().float()[0].cpu())
    handle=runner.module.register_forward_hook(hook)
    try:
        with torch.no_grad():runner.model(input_ids=torch.tensor([ids],device=runner.device),use_cache=False,logits_to_keep=1)
    finally:handle.remove()
    return states[0]

def collect_pool(runner,items,count,seed):
    rng=np.random.default_rng(seed);hs=[];manifest=[]
    for item in items:
        ids=item['ids'][:768]
        h=capture_ids(runner,ids)
        hs.append(h[1:]);manifest.extend({'source':item['id'],'token_position':j,'token_id':ids[j]} for j in range(1,len(ids)))
    full=torch.cat(hs)
    if len(full)<count:raise ValueError(f'Insufficient distinct replay positions {len(full)} < {count}')
    idx=rng.choice(len(full),count,replace=False)
    return full[idx], [manifest[i] for i in idx]

def replay_constants(runner,subset,h):
    parts=[];l0=[];active=torch.zeros(runner.sae.width,dtype=torch.bool,device=runner.device)
    with torch.no_grad():
        for chunk in h.split(512):
            chunk=chunk.to(runner.device);z=runner.sae.encode(chunk)
            parts.append((runner.sae.decode(z)-z[:,subset.indices]@runner.sae.W_dec[subset.indices]).cpu())
            l0.append(((z>0).sum(-1)-(z[:,subset.indices]>0).sum(-1)).cpu());active|=(z>0).any(0)
    return {'h':h,'frozen_part':torch.cat(parts),'frozen_l0':torch.cat(l0),'original_dead_fraction':float((~active).float().mean())}

def prepare(cfg,out,runner):
    out.mkdir(parents=True,exist_ok=True)
    ensure_preparation_compatible(out,cfg)
    (out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
    splits=load_training_splits(cfg,out);t=cfg['training'];sub=TrainableSAESubset(runner.sae,t['target'],t['local_features'],t['ste_bandwidth'])
    dump(out/'subset.json',{'target':t['target'],'indices':sub.indices.tolist(),'trainable_parameters':sum(p.numel() for p in sub.parameters())})
    preparation_start=time.monotonic();protocol={};scale_h=[]
    for kind in ['minimal','legacy','strong','ood_a','ood_b']:
        path=out/f'discovery_{kind}.json'
        rows=json.loads(path.read_text()) if path.exists() else generate(runner,splits['discovery'],cfg,kind)
        dump(path,rows);protocol[kind]=dict(paired(rows,rows),completion_rate=float(np.mean([r['completed_normally'] for r in rows])))
        log(f'discovery {kind}: J={protocol[kind]["J"]:.3f} A={protocol[kind]["A"]:.3f}')
    for s in splits['discovery']:scale_h.append(runner.capture(task_prompt(s,cfg),32).cpu())
    h=torch.cat(scale_h).to(runner.device);scales={}
    with torch.no_grad():
        for feature in [10760,10678]:
            z=runner.sae.encode_feature(h,feature);positive=z[z>0]
            if len(positive)<20:raise ValueError(f'Target scale insufficient positive samples: {feature} {len(positive)}')
            scales[str(feature)]={'s':float(torch.quantile(positive,.75)),'positive_positions':len(positive),'total_positions':len(z)}
    dump(out/'protocol.json',{'discovery':protocol,'scales':scales,'main_template':'no JSON request or examples; question/options plus neutral end instruction'})
    dump(out/'protocol_gate.json',check_protocol_gate(cfg,protocol['minimal']))
    rows_by_split={}
    for split in ['train','validation']:
        path=out/f'{split}_baseline.json';samples=splits[split];variants=[i%2 if split=='train' else 0 for i in range(len(samples))]
        rows=json.loads(path.read_text()) if path.exists() else generate(runner,samples,cfg,variants=variants)
        dump(path,rows);rows_by_split[split]=rows
        log(f'{split} baseline: {paired(rows,rows)}')
    behavior=[];option_ids=[runner.tokenizer.encode(a,add_special_tokens=False) for a in 'ABCD']
    assert all(len(x)==1 for x in option_ids) and len(set(x[0] for x in option_ids))==4
    option_ids=[x[0] for x in option_ids];prefixes=['{"answer":"','Answer: ']
    prefix_ids=[runner.tokenizer.encode(p,add_special_tokens=False) for p in prefixes]
    # Explicitly verify the exact option continuation event for both semantic slots.
    for p,ids in zip(prefixes,prefix_ids):
        for a,aid in zip('ABCD',option_ids):assert runner.tokenizer.decode(ids+[aid],clean_up_tokenization_spaces=False)==p+a
    for row in rows_by_split['train']:
        if row['parsed_answer'] is None:continue
        y=structure_tokens(runner.tokenizer,row['parsed_answer'],cfg['stop']['literal'])
        behavior.append({'sample_id':row['sample_id'],'prompt':row['prompt'],'a0':row['parsed_answer'],'gold_answer':row['gold_answer'],'target':y})
    if not behavior:raise ValueError('No extractable baseline training answers; no gold substitution allowed')
    refs=[]
    for start in range(0,len(behavior),8):
        part=behavior[start:start+8];slots=[]
        for ids in prefix_ids:
            with torch.no_grad():logits,_=runner.batch_forward([r['prompt'] for r in part],[ids]*len(part));q,m=option_distribution(logits[:,0],option_ids)
            slots.append((q.cpu(),m.cpu()))
        for i,row in enumerate(part):
            row['slot_logq']=[x[0][i].tolist() for x in slots];row['slot_logmass']=[float(x[1][i]) for x in slots]
            row['slot_argmax']=['ABCD'[int(x[0][i].argmax())] for x in slots]
    if cfg.get('protocol_version')=='answer_line_v2':
        baseline_by_id={r['sample_id']:r for r in rows_by_split['train']}
        for row in behavior:
            raw=baseline_by_id[row['sample_id']]['raw_generated_token_ids'];aid=option_ids['ABCD'.index(row['a0'])]
            # Preserve the actual original answer decision, not an artificial JSON slot.
            positions=[i for i,tok in enumerate(raw) if tok==aid]
            if not positions:raise ValueError(f'Cannot locate exact single-token original answer: {row["sample_id"]}')
            at=positions[0];prefix=raw[:at]
            with torch.no_grad():
                logits,_=runner.batch_forward([row['prompt']],[prefix]);q,m=option_distribution(logits[:,0],option_ids)
            row.update(natural_prefix_ids=prefix,natural_prefix_text=runner.tokenizer.decode(prefix,skip_special_tokens=False),
                natural_logq=q[0].tolist(),natural_logmass=float(m[0]),natural_argmax='ABCD'[int(q[0].argmax())])
    dump(out/'behavior_references.json',{'rows':behavior,'excluded':len(splits['train'])-len(behavior),'option_ids':option_ids,'prefixes':prefixes,'prefix_ids':prefix_ids,'argmax_disagreement_rate':[np.mean([r['slot_argmax'][b]!=r['a0'] for r in behavior]) for b in range(2)]})
    log(f'behavior references: {len(behavior)}/{len(splits["train"])}')
    repr_cache={};repr_logs={};natural_train=list(rows_by_split['train']);natural_eval=list(rows_by_split['validation'])
    for split in ['train','validation']:
        pairs=[];all_records=[]
        for variant in [0,1]:
            conditions=['json','plain'] if split=='train' or variant==0 else ['repr_unseen','plain']
            rpair=[]
            for kind in conditions:
                path=out/f'repr_{split}_{variant}_{kind}.json'
                rows=json.loads(path.read_text()) if path.exists() else generate(runner,splits[split],cfg,kind,variants=[variant]*len(splits[split]))
                dump(path,rows);rpair.append(rows)
                if split=='train':natural_train.extend(rows)
                else:natural_eval.extend(rows)
            for a,b in zip(*rpair):
                good=bool(a['format_valid'] and b['answer_text'].strip() in 'ABCD' and len(b['answer_text'].strip())==1 and a['parsed_answer']==b['parsed_answer'])
                entry={'sample_id':a['sample_id'],'variant':variant,'json_success':a['format_valid'],'plain_success':len(b['answer_text'].strip())==1 and b['answer_text'].strip() in 'ABCD','same_answer':a['parsed_answer']==b['parsed_answer'],'accepted':good}
                if good:
                    pairs.append(torch.stack([runner.capture(a['prompt'],1)[0].cpu(),runner.capture(b['prompt'],1)[0].cpu()]))
                all_records.append(entry)
        if not pairs:raise ValueError(f'No actual same-answer JSON/Plain representation pairs: {split}')
        repr_cache[split]=torch.stack(pairs);repr_logs[split]={'attempted':len(all_records),'accepted':len(pairs),'records':all_records}
        log(f'{split} representation actual same-answer pairs: {len(pairs)}/{len(all_records)}')
    dump(out/'representation_manifest.json',repr_logs)
    with torch.no_grad():pre=sub.pre(repr_cache['train'].to(runner.device))[...,0];temperature=max(float(pre.std()),.001)
    train_texts,eval_texts=general_texts(cfg)
    replay={};pool_manifests={}
    for split,rows,texts,count in [('train',natural_train,train_texts,t['replay_positions']),('eval',natural_eval,eval_texts,t['replay_eval_positions'])]:
        task_items=[{'id':f'{r["sample_id"]}:{r["prompt_hash"]}','ids':runner.tokenizer.encode(r['prompt'],add_special_tokens=True)+r['raw_generated_token_ids']} for r in rows]
        # Distinct positions per prompt trace; representation variants are part of that question's split.
        seen=set();task_items=[r for r in task_items if not(r['id'] in seen or seen.add(r['id']))]
        text_items=[{'id':r['id'],'ids':runner.tokenizer.encode(r['text'],add_special_tokens=True)} for r in texts]
        ht,mt=collect_pool(runner,task_items,count//2,cfg['seed']);hg,mg=collect_pool(runner,text_items,count-count//2,cfg['seed']+1)
        replay[split]=replay_constants(runner,sub,torch.cat([ht,hg]));pool_manifests[split]=mt+mg
        log(f'replay {split}: {len(ht)} question + {len(hg)} generic positions')
    torch.save({'replay':replay,'representation':repr_cache,'temperature':temperature,'margin':.5*temperature},out/'activation_cache.pt')
    dump(out/'replay_manifest.json',{'model_revision':cfg['model']['revision'],'sae_coordinates':cfg['sae']['normalization'],'layer':cfg['sae']['layer'],'pools':pool_manifests,'eval_texts_for_nll':eval_texts[:16]})
    dump(out/'preparation_summary.json',{'elapsed_seconds':time.monotonic()-preparation_start,'behavior_n':len(behavior),'representation_pairs':{k:len(v) for k,v in repr_cache.items()},'temperature':temperature,'margin':temperature*.5,'software':{'torch':torch.__version__,'python':platform.python_version()},'gpu':torch.cuda.get_device_name(),'peak_gpu_GB':torch.cuda.max_memory_allocated()/1e9})
    log('Preparation complete')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--out',required=True);args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text());torch.manual_seed(cfg['seed']);torch.set_num_threads(8)
    prepare(cfg,Path(args.out),BehaviorTrainingRunner(cfg))
