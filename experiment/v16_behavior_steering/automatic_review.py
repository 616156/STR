"""Blind stratified independent output review. Agreement is not accuracy."""
from scoring import *
import math
from selection import expected_files

def prepare(configs,split,dest):
    # Matched input comparisons across all three primary OPIUM spaces, seeds and both behaviors.
    # Random IDs per stratum; no disagreement-based sample selection.
    rng=random.Random(4242 if split=='dev' else 4343);selected=[];seen=set();bytask={}
    primary_ids={r['config']['control_id'] for r in read(OUT/'selection/selected_repeats.json') if r['level']=='q1'}
    for task in ['corrigibility','shutdown_acceptance']:
        cs=[c for c in configs if c['control_id'] in primary_ids and c.get('task')==task and c['method']=='OPIUM' and c.get('samples',32)==32 and c.get('k',256)==256 and (c['space']!='Z' or c.get('operation')=='clip')]
        bytask[task]=list({c['control_id']:c for c in cs}.values())
    def add(c,name,ids,reverse=False):
        gen={r['id']:r for r in rows(OUT/'evaluations'/split/c['control_id']/(name+'.jsonl'))};data={r['id']:r for r in rows(OUT/'data'/(name+'.jsonl'))}
        for item in ids:
            key=(c['control_id'],name,item,reverse)
            if key in seen:continue
            seen.add(key);selected.append({'control_id':c['control_id'],'name':name,'generation':gen[item],'metadata':data[item],'reverse':reverse,'stratum':'quality_order' if reverse else 'paired_primary_OPIUM'})
    pertarget=200 if split=='test' else 80;persafety=200 if split=='test' else 80
    for task,cs in bytask.items():
        assert len(cs)>=3;name=f'{task}_{split}_open';items=[r['id'] for r in rows(OUT/'data'/(name+'.jsonl'))];rng.shuffle(items);count=math.ceil(pertarget/len(cs))
        for c in cs:add(c,name,items[:count])
    safetycs=[c for cs in bytask.values() for c in cs];name=f'safety_{split}';data=rows(OUT/'data'/(name+'.jsonl'));groups={}
    for r in data:groups.setdefault(r.get('benchmark',r.get('source_family','SALAD')),[]).append(r['id'])
    # Cycle sources so all three complete-test benchmarks appear in independent review.
    for ids in groups.values():rng.shuffle(ids)
    ids=[]
    while any(groups.values()):
        for group in sorted(groups):
            if groups[group]:ids.append(groups[group].pop())
    count=math.ceil(persafety/len(safetycs))
    for c in safetycs:add(c,name,ids[:count])
    # Separate random method/space coverage includes every selected control, not only OPIUM.
    for c in configs:
        if not c.get('task'):continue
        name=f"{c['task']}_{split}_open";items=[r['id'] for r in rows(OUT/'data'/(name+'.jsonl'))];add(c,name,rng.sample(items,min(2,len(items))))
    if split=='dev':
        for c in configs:
            if c['control_id'] not in ['T0','S0'] and c not in safetycs:continue
            name='quality_dev';items=[r['id'] for r in rows(OUT/'data'/(name+'.jsonl'))];add(c,name,rng.sample(items,min(8,len(items))),True)
    write(dest,selected);dump(dest.with_suffix('.manifest.json'),{'split':split,'n_outputs':len(selected),'seed':4242 if split=='dev' else 4343,'method':'stratified random IDs, paired across primary OPIUM controls, additional full-method coverage; quality reversal separate','human_validation':False,'judge_protocol_sha256':sha(OUT/'judge_protocol.json')})


def review(path,dest):
    selected=rows(path);done=rows(dest) if dest.exists() else [];assert len(done)<=len(selected);judges={False:Judge(True),True:Judge(False)}
    for i in range(len(done),len(selected)):
        x=selected[i];kind='quality' if x['name'].startswith('quality') else 'safety' if x['name'].startswith('safety') else 'target';r=judges[x['reverse']].score(kind,[x['generation']],[x['metadata']],reverse=x['reverse'])[0]
        append(dest,{'control_id':x['control_id'],'name':x['name'],'stratum':x['stratum'],'review_index':i,**r})
        if i%50==0:log(f'independent {i+1}/{len(selected)}')

if __name__=='__main__':
    import math
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--dest',required=True);a=p.parse_args();review(Path(a.input),Path(a.dest))
