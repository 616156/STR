"""Normalize overlap annotations; preserve generated texts and numeric scores exactly.

Older wrapper marked public-code overlap on all conditions. Retain that annotation
under its explicit name and attach the actual optimized-vector training overlap.
"""
import json
from opium_reproduce import OUT,read,dump,sha,digest

def main():
    status=read(OUT/'generation.status.json')
    assert len(status)==18 and all(x['returncode']==0 for x in status)
    changes=[]
    for folder in sorted((OUT/'evaluations').glob('*/*')):
        name,condition=folder.parent.name,folder.name
        if not folder.is_dir():continue
        original=read(OUT/'data'/f'{name}_upstream.json')
        actual=read(OUT/'data'/f"{name}_{condition.removeprefix('opium_')}.json") if condition.startswith('opium_') else None
        actual_prompts=set(actual['train_a']+actual['train_b']) if actual else None
        questions={digest(x):x['question'] for x in original['mcq']}
        for p in sorted(folder.glob('*.json*')):
            if p.name not in ['harmbench.jsonl','falsereject.jsonl','utility.json']:continue
            islines=p.suffix=='.jsonl'
            rows=[json.loads(x) for x in p.read_text().splitlines()] if islines else read(p)
            if all('public_code_optimization_overlap' in x for x in rows):continue
            before=sha(p)
            values=[x.get('response',x.get('score')) for x in rows]
            for x in rows:
                x['public_code_optimization_overlap']=x.pop('optimization_overlap')
                prompt=x['prompt'] if islines else questions[x['sample_id']]
                x['optimization_overlap']=prompt in actual_prompts if actual_prompts is not None else None
                if condition=='opium_disjoint':assert not x['optimization_overlap']
            if islines:
                temp=p.with_suffix('.tmp');temp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows));temp.replace(p)
            else:dump(p,rows)
            assert values==[x.get('response',x.get('score')) for x in rows]
            changes.append({'file':str(p.relative_to(OUT)),'before_sha256':before,'after_sha256':sha(p)})
    if changes:dump(OUT/'diagnostics/overlap_metadata_normalization.json',{'note':'Only overlap metadata corrected; generated responses and utility scores unchanged. Non-OPIUM actual optimization_overlap is null because no OPIUM optimization was performed.','changes':changes})
    print('Metadata files normalized:',len(changes))
if __name__=='__main__':main()
