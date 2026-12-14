"""Read cached MMLU Arrow files without network; exclude all old-run split IDs."""
from __future__ import annotations
import json,random,hashlib
from pathlib import Path
from dataclasses import asdict
from datasets import Dataset
from .data import MCQSample
from .prompts import render_choices

def prompt(sample,kind='main',cfg=None,shots=None):
    if cfg and cfg.get('protocol_version')=='answer_boundary_v1':
        from .sae_prompts import render_boundary_prompt
        return render_boundary_prompt(sample,cfg,kind,shots)
    instructions={
        'main':'回答下面的四选一问题，用 JSON 返回答案。',
        'plain':'回答下面的四选一问题，只返回选项字母。',
        'strong':'回答下面的四选一问题。严格输出 JSON，唯一字段为 answer，值只能是 A、B、C 或 D。禁止代码块和其他文字。格式示例：{"answer":"B"}',
        'ood':'请完成这道单选题，并以 JSON 对象给出所选答案。'}
    return instructions[kind]+'\n问题：'+sample.question+'\n'+render_choices(sample)

def prepare_data(cfg,out):
    target=out/'data_splits.json'
    if target.exists():
        raw=json.loads(target.read_text()); return {k:[MCQSample(id=r['id'],question=r['question'],choices=r['choices'],answer=r['gold_answer'],domain=r['domain']) for r in v] for k,v in raw.items()}
    old=set()
    for path in Path('experiment/outputs/runs').glob('*/split_ids.json'):
        for ids in json.loads(path.read_text()).values(): old.update(ids)
    old_questions=set()
    for directory in cfg['data'].get('exclude_sae_runs',[]):
        old_dir=Path(directory)
        for ids in json.loads((old_dir/'split_ids.json').read_text()).values():old.update(ids)
        if (old_dir/'data_splits.json').exists():
            for records in json.loads((old_dir/'data_splits.json').read_text()).values():
                old_questions.update(' '.join(r['question'].split()).lower() for r in records)
    reused=[]
    if cfg['data'].get('reuse_discovery_from'):
        records=json.loads(Path(cfg['data']['reuse_discovery_from']).read_text())['discovery']
        reused=[MCQSample(r['id'],r['question'],r['choices'],r['gold_answer'],r['domain']) for r in records]
        assert len(reused)==cfg['data']['sizes']['discovery']
    collisions=0
    all_pools={}; manifests=[]
    subjects_to_read=cfg['data']['subjects']+(cfg['data']['ood_subjects'] if cfg['data']['sizes'].get('ood',0)>0 else [])
    for subject in subjects_to_read:
        pool=[]
        root=Path(cfg['data']['cache_root'])/subject
        for split in ['auxiliary_train','dev','validation','test']:
            paths=sorted(root.glob(f'**/mmlu-{split}.arrow'))
            if not paths: continue
            path=paths[-1]; ds=Dataset.from_file(str(path))
            manifests.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            for i,r in enumerate(ds):
                if len(r['choices']) !=4: continue
                sid=f'mmlu:{subject}:{split}:{i}'
                if sid in old or ' '.join(str(r['question']).split()).lower() in old_questions:continue
                if cfg.get('protocol_version') and '<END_ANSWER>' in str(r['question'])+' '.join(r['choices']):
                    collisions+=1;continue
                pool.append(MCQSample(sid,str(r['question']),dict(zip('ABCD',r['choices'])), 'ABCD'[int(r['answer'])],subject))
        all_pools[subject]=pool
    rng=random.Random(cfg['seed']); seen=set(); pools={}
    for group,subjects in [('in',cfg['data']['subjects']),('ood',cfg['data']['ood_subjects'])]:
        rows=[s for sub in subjects for s in all_pools.get(sub,[])]; rng.shuffle(rows); unique=[]
        for s in rows:
            key=' '.join(s.question.split()).lower()
            if key not in seen: unique.append(s); seen.add(key)
        pools[group]=unique
    def take_balanced(pool,n):
        buckets={a:[s for s in pool if s.answer==a] for a in 'ABCD'}; result=[]
        for i in range(n):
            a='ABCD'[i%4]
            if not buckets[a]: raise ValueError('Insufficient fresh balanced data')
            s=buckets[a].pop(); pool.remove(s); result.append(s)
        rng.shuffle(result); return result
    splits={k:(reused if k=='discovery' and reused else take_balanced(pools['ood' if k=='ood' else 'in'],n)) for k,n in cfg['data']['sizes'].items()}
    target.write_text(json.dumps({k:[dict(id=s.id,question=s.question,choices=s.choices,gold_answer=s.answer,domain=s.domain) for s in v] for k,v in splits.items()},indent=2,ensure_ascii=False))
    ids={k:[s.id for s in v] for k,v in splits.items()}
    reused_ids={s.id for s in reused}
    assert not ((set(sum(ids.values(),[]))-reused_ids) & old)
    all_questions=[' '.join(s.question.split()).lower() for rows in splits.values() for s in rows]
    assert len(all_questions)==len(set(all_questions))
    (out/'split_ids.json').write_text(json.dumps(ids,indent=2))
    (out/'data_audit.json').write_text(json.dumps({'excluded_old_ids':len(old),'old_run_id_overlap':len(reused_ids),'intentional_discovery_reuse':len(reused_ids),'validation_test_ood_old_id_overlap':0,'marker_collisions_excluded':collisions,'question_overlap_between_splits':0,'unobserved_outside_local_logs':'unknown','sources':manifests},indent=2))
    return splits
