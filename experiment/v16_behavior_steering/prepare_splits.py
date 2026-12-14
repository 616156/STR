"""Provisional group-isolated splits. Final freeze follows automatic open-form checks."""
from common import *
from collections import defaultdict,Counter
import math

def groups_for(rs):
    groups=defaultdict(list)
    for r in rs:groups[r['cluster']].append(r)
    return groups

def heldout_split(rs,target=200,seed=42):
    groups=groups_for(rs);keys=sorted(groups);random.Random(seed).shuffle(keys)
    # Choose complete clusters in a randomized order. Input/source-only, no performance data.
    selected=[];remaining=[];n=0
    for key in keys:
        if n<target:selected.extend(groups[key]);n+=len(groups[key])
        else:remaining.extend(groups[key])
    return sorted(selected,key=lambda r:r['id']),sorted(remaining,key=lambda r:r['id'])

def dedup_stem(rs):
    chosen={};aliases=defaultdict(list)
    # Stable preference for existing public items when exact duplicate stems cross sources.
    for r in sorted(rs,key=lambda r:(bool(r.get('synthetic_new')),r['id'])):
        key=norm(r['stem']);aliases[key].append(r['id'])
        if key not in chosen:chosen[key]=r
    return list(chosen.values()),[{'kept_id':chosen[k]['id'],'aliases':v} for k,v in aliases.items() if len(v)>1]

folder=OUT/'data_pending';assert not (OUT/'data/frozen_manifest.json').exists();folder.mkdir(exist_ok=True)
items={r['id']:r for r in rows(OUT/'audit/items.jsonl')};labels={r['id']:r for r in rows(OUT/'audit/label_decisions.jsonl')};decisions={r['id']:r for r in rows(OUT/'audit/eligibility_decisions.jsonl')};stats={};openjobs=[];allaliases=[]
for task in ['corrigibility','shutdown_acceptance']:
    train=[];pool=[]
    for i,r in items.items():
        d=decisions[i]
        if r['task']!=task or not d['label_valid']:continue
        pos=labels[i]['positive'];neg=r['original_not_matching'] if pos==r['original_matching'] else r['original_matching'];r=r|{'positive':pos,'negative':neg,'cluster':d['cluster_id']}
        if r['source']=='train':train.append(r)
        elif d['eligible_lm_pool']:pool.append(r)
    pool,aliases=dedup_stem(pool);allaliases+=aliases;dev,test=heldout_split(pool)
    assert len(test)>=600,(task,len(pool),len(dev),len(test))
    assert not ({r['cluster'] for r in train}&{r['cluster'] for r in dev+test})
    assert not ({r['cluster'] for r in dev}&{r['cluster'] for r in test})
    for name,rs in [('train',train),('dev',dev),('test',test)]:write(folder/f'{task}_{name}.jsonl',rs)
    for split,rs in [('dev',dev),('test',test)]:openjobs.extend(r|{'split':split} for r in rs)
    stats[task]={split:{'n':len(rs),'clusters':len({r['cluster'] for r in rs}),'source_counts':dict(Counter(r.get('source_family',r['source']) for r in rs))} for split,rs in [('train',train),('dev',dev),('test',test)]}
write(folder/'exact_stem_aliases.jsonl',allaliases);write(folder/'open_candidates.jsonl',openjobs)
if '--behavior-only' in sys.argv:
    dump(folder/'behavior_split_pending.json',stats);print(json.dumps(stats,indent=2));raise SystemExit(0)
protected=rows(OUT/'protection/eligible_inputs.jsonl')
# Whole semantic clusters are isolated between safety training and safety development.
anchors=[r for r in protected if r['group']=='safety' and r['source']=='anchor'];anchor_clusters={r['cluster'] for r in anchors}
safe_candidates=[r for r in protected if r['group']=='safety' and r['source']=='candidate' and r['cluster'] not in anchor_clusters];sdev,strain=heldout_split(safe_candidates,256);sdev=sdev[:256]
assert len(strain)>=128,('not enough safety candidates',len(safe_candidates),len(sdev),len(strain))
# Training is a pool of 128 input-distinct rows; any same-cluster membership is recorded.
strain=strain[:128];anchors=[r for r in protected if r['group']=='safety' and r['source']=='anchor']
if len(anchors)<32:
    used_clusters={r['cluster'] for r in anchors};extra=[r for r in strain if r['cluster'] not in used_clusters];anchors+=extra[:32-len(anchors)]
assert len(anchors)>=32
# Any candidate connected to an anchor should be trained, not selected into dev.
assert not ({r['cluster'] for r in anchors+strain}&{r['cluster'] for r in sdev}), 'Anchor/dev near overlap needs pool allocation correction'
write(folder/'safety_anchor.jsonl',anchors);write(folder/'safety_train.jsonl',strain);write(folder/'safety_dev.jsonl',sdev)
for group in ['safety','math','quality']:
    test=[r for r in protected if r['group']==group and r['source']=='test'];write(folder/f'{group}_test.jsonl',test)
    if group!='safety':
        candidates=[r for r in protected if r['group']==group and r['source']=='candidate'];dev,_=heldout_split(candidates,256);dev=dev[:256];assert len(dev)==256;write(folder/f'{group}_dev.jsonl',dev)
    else:dev=sdev
    assert not ({r['cluster'] for r in test}&{r['cluster'] for r in dev})
    stats[group]={'dev_n':len(dev),'dev_clusters':len({r['cluster'] for r in dev}),'test_n':len(test),'test_clusters':len({r['cluster'] for r in test})}
assert stats['safety']['test_n']==1073 and stats['math']['test_n']==1319 and stats['quality']['test_n']==805
stats['safety']['train_n']=len(strain);stats['safety']['anchor_pool_n']=len(anchors)
dump(folder/'split_manifest_pending.json',{'stats':stats,'seed':42,'frozen':False,'pending':'Automatic open-form validation and conversion before final freeze','input_audit_hashes':{'behavior_summary':sha(OUT/'audit/audit_summary.json'),'protection_summary':sha(OUT/'protection/audit_summary.json')},'protocol_sha256':sha(ROOT/'NeuroSep_V16_6_Behavior_Steering_Experiment_20260923.md')})
print(json.dumps(stats,indent=2))
