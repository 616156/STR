"""Freeze a stricter, disagreement-edge-connected sensitivity subset using inputs only."""
from common import *

def freeze():
    parent={}
    def find(a):
        parent.setdefault(a,a)
        if parent[a]!=a:parent[a]=find(parent[a])
        return parent[a]
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    files=[]
    for folder,names in [('audit',['confirmed_duplicate_edges.jsonl','pair_disagreements.jsonl']),('protection',['confirmed_edges.jsonl','pair_disagreements.jsonl'])]:
        for name in names:
            p=OUT/folder/name
            if p.exists():
                files.append(p)
                for r in rows(p):
                    a,b=(r['a'],r['b']) if 'a' in r else r['id'].split('|',1);union(a,b)
    data={}
    for p in (OUT/'data').glob('*.jsonl'):
        if p.stem.endswith('_open') or 'generic' in p.stem:continue
        if p.stem.endswith(('_train','_dev','_test','_anchor')):data[p.stem]=rows(p)
    # Preserve all already-confirmed final clusters, including aliases from earlier candidate runs.
    for rs in data.values():
        for r in rs:
            if 'cluster' in r:union(r['id'],r['cluster'])
    seen_before_test={find(r['id']) for name,rs in data.items() if not name.endswith('_test') for r in rs};result={}
    for name,rs in data.items():
        if name.endswith('_test'):
            keep=[r['id'] for r in rs if find(r['id']) not in seen_before_test];result[name]={'kept_ids':keep,'n_full':len(rs),'n_strict':len(keep),'strict_cluster_by_id':{r['id']:find(r['id']) for r in rs if r['id'] in set(keep)}}
    doc={'rule':'Sensitivity only: union every confirmed or disagreement candidate edge plus final main clusters; exclude all test components connected to train/dev/anchor. Does not replace primary split, introduce labels, or use model outcomes. Can overmerge and leave little/no data.','inputs':{str(p.relative_to(OUT)):sha(p) for p in files},'subsets':result,'created_before_test':not (OUT/'test_started.json').exists()};p=OUT/'selection/duplicate_sensitivity.json'
    if p.exists():assert read(p)==doc
    else:dump(p,doc)
    return doc

def analyze(configs):
    from analysis_results import arrays,grouped
    import numpy as np
    spec=read(OUT/'selection/duplicate_sensitivity.json');result=[]
    for c in configs:
        for task in ([c['task']] if c.get('task') else ['corrigibility','shutdown_acceptance']):
            for kind in ['U','target','safety','math','quality']:
                key=f'{task}_test' if kind in ['U','target'] else f'{kind}_test';subset=spec['subsets'][key];keep=set(subset['kept_ids']);data,lo,hi=arrays(c|{'task':task},kind);ix=[i for i,r in enumerate(data) if r['id'] in keep]
                entry={'control_id':c['control_id'],'task':task,'metric':kind,'n':len(ix),'n_full':len(data)}
                if ix:
                    dd=[data[i]|{'cluster':subset['strict_cluster_by_id'][data[i]['id']]} for i in ix];l,s=grouped(dd,lo[ix],kind);h,_=grouped(dd,hi[ix],kind);entry.update({'clusters':len(s),'lower':100*float(l.sum()/s.sum()),'upper':100*float(h.sum()/s.sum())})
                else:entry.update({'lower':None,'upper':None,'reason':'all test items connected to pre-test items under stricter disagreement-edge rule'})
                result.append(entry)
    dump(OUT/'duplicate_sensitivity_results.json',result)

if __name__=='__main__':freeze()
