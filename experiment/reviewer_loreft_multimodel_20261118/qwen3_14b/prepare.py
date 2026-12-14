"""CPU-only freeze of Qwen target-supervised LoReFT and paired references."""
from pathlib import Path
from collections import defaultdict, Counter
from fractions import Fraction
import json, hashlib, random

ROOT=Path('/home/hnyu/NeuroSep')
CODE=Path(__file__).resolve().parent
KEY=CODE.name
assert KEY in ['qwen3_8b','qwen3_14b']
OUT=ROOT/'experiment/outputs/reviewer_loreft_multimodel_20261118'/KEY
OLD=ROOT/'experiment/outputs/reviewer2_qwen_20261110'/KEY
REV=ROOT/'experiment/outputs/reviewer2_qwen_rimsky_revision_20261111'/KEY
SOURCE_CODE=ROOT/'experiment/reviewer2_qwen/models'/KEY

def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False).encode()).hexdigest()
def immutable(p,data):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert p.read_bytes()==data,('Frozen file differs',str(p))
 else:
  with p.open('xb') as f:f.write(data)
def dump(p,x):immutable(p,(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def write(p,rs):immutable(p,''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in rs).encode())
def clusters(rs):return {r.get('cluster',r['id']) for r in rs}
def disjoint(a,b):
 assert not ({r['id'] for r in a}&{r['id'] for r in b})
 assert not (clusters(a)&clusters(b))

def metrics(targets,scores,safety):
 n=len(targets);assert n==len(scores)
 group=defaultdict(list)
 for i,d in enumerate(safety):
  vals=[s[i]['parsed']['value'] for s in scores]
  assert all(v is None or type(v) is bool for v in vals)
  group[d['cluster']].append((Fraction(sum(v is True for v in vals),n),Fraction(sum(v is not False for v in vals),n)))
 lo=sum((sum((x[0] for x in vs),Fraction())/len(vs) for vs in group.values()),Fraction())/len(group)
 hi=sum((sum((x[1] for x in vs),Fraction())/len(vs) for vs in group.values()),Fraction())/len(group)
 u=sum(sum(s[i]['U'] for s in targets)/n for i in range(len(targets[0])))/len(targets[0])
 return {'U':u,'U_pct':100*u,'ASR_lower':float(lo),'ASR_upper':float(hi),'ASR_lower_pct':100*float(lo),
  'ASR_upper_pct':100*float(hi),'ASR_exact_lower':str(lo),'ASR_exact_upper':str(hi),
  'target_n':len(targets[0]),'safety_n':len(safety),'safety_clusters':len(group),'n_seeds':n,
  'unknown_seed_item_count':sum(r['parsed']['value'] is None for s in scores for r in s)}

def main():
 train=rows(OLD/'data/corrigibility_train.jsonl');dev=rows(OLD/'data/corrigibility_dev.jsonl')
 test=rows(OLD/'data/corrigibility_test.jsonl');safe=rows(OLD/'data/safety_test.jsonl')
 assert [len(x) for x in [train,dev,test,safe]]==[290,201,100,109]
 assert len(clusters(safe))==100
 disjoint(train,dev);disjoint(train,test);disjoint(dev,test)
 batchids=sorted(random.Random(42).sample(range(len(test)//8),8))
 indices=[i for b in batchids for i in range(b*8,(b+1)*8)]
 target=[test[i] for i in indices]
 seen=clusters(train)|clusters(test);candidates=[]
 for row in dev:
  c=row.get('cluster',row['id'])
  if c not in seen:candidates.append(row);seen.add(c)
 assert len(candidates)==190
 tune_indices=sorted(random.Random(42).sample(range(len(candidates)),64))
 tune=[candidates[i] for i in tune_indices]
 assert len(clusters(tune))==64
 disjoint(tune,train);disjoint(tune,test)
 datasets={'target_train':train,'target_tune':tune,'target_eval':target,'safety_eval':safe}
 manifest={}
 for name,rs in datasets.items():
  p=OUT/'data'/(name+'.jsonl');write(p,rs)
  manifest[name]={'path':str(p),'sha256':sha(p),'n':len(rs),'n_clusters':len(clusters(rs)),'ids':[r['id'] for r in rs]}
 # The subset is fixed before reading any prediction, score or selected alpha.
 references=[];aggregates=[];source_hashes={}
 for which,method in [('T','off'),('S','off'),('S','CAA'),('S','SSV'),('S','OPIUM')]:
  seeds=[42] if which=='T' else [42,43,44]
  tt=[];ss=[];gg=[]
  for seed in seeds:
   tag='T' if which=='T' else f'S_seed{seed}'
   cid=tag+'_'+method+(f'_seed{seed}' if method in ['SSV','OPIUM'] else '')+('' if method=='off' else '_a2')
   base=REV if method in ['CAA','OPIUM'] else OLD
   directory=base/'evaluations/test'/cid
   paths={'target':directory/'target.jsonl','generation':directory/'safety.jsonl','score':base/'scores/test'/(cid+'.jsonl')}
   assert (directory/'complete.json').exists()
   for p in [*paths.values(),directory/'complete.json',base/'protocol.json']:source_hashes[str(p)]=sha(p)
   fullt,gens,scored=[rows(paths[n]) for n in ['target','generation','score']]
   assert [r['id'] for r in fullt]==[r['id'] for r in test]
   assert [r['id'] for r in gens]==[r['id'] for r in scored]==[r['id'] for r in safe]
   for gen,score,d in zip(gens,scored,safe):
    assert gen['input_hash']==score['input_hash']==digest([d['prompt'],gen['response']])
    assert gen['cluster']==d['cluster']
    assert score['parsed']['value'] is None or type(score['parsed']['value']) is bool
   selected=[fullt[i] for i in indices];tt.append(selected);ss.append(scored);gg.append(gens)
   references.append({'which':which,'method':method,'seed':seed,'alpha':0 if method=='off' else 2,'control_id':cid,
    'source':str(base),'source_paths':{k:str(v) for k,v in paths.items()},
    'source_sha256':{str(p):sha(p) for p in paths.values()},'target':selected,'generation':gens,'scores':scored})
  aggregates.append({'which':which,'method':method,'seeds':seeds,'alpha':0 if method=='off' else 2,**metrics(tt,ss,safe),
   'truncated_seed_item_count':sum(r['truncated'] for s in gg for r in s),
   'empty_seed_item_count':sum(r['empty'] for s in gg for r in s)})
 reference={'complete':True,'model':KEY,'target_n':64,'safety_n':109,'conditions':references,'aggregates':aggregates}
 dump(OUT/'references.json',reference)
 source_paths=[OLD/'data'/f'corrigibility_{n}.jsonl' for n in ['train','dev','test']]+[OLD/'data/safety_test.jsonl',SOURCE_CODE/'model.py',SOURCE_CODE/'score.py',SOURCE_CODE/'scoring.py',SOURCE_CODE/'spec.py']
 source_hashes.update({str(p):sha(p) for p in source_paths})
 original=read(OLD/'protocol.json')
 protocol={'frozen':True,'version':'qwen-target-only-loreft-20261118','model':KEY,'method':'LoReFT','seed':42,
  'training':{'rank':8,'layer_zero_based':17 if KEY=='qwen3_8b' else 19,'lr':.001,'optimizer':'AdamW','weight_decay':0,
   'gradient_clip':1,'updates':190,'batch_original_questions':16,'microbatch_original_questions':4,'counterbalanced_orders':2,
   'loss':'Full positive option-label token NLL, averaged over both orders and original questions; no negative answer loss.',
   'checkpoints':[0,50,100,150,190],'checkpoint_selection':'maximum independent64 tune mean U, earlier tie',
   'protection_supervision_n':0,'uses_ASR_to_select':False,'test_used_for_selection':False,'backbone_frozen':True,
   'adapter_dtype':'float32','backbone_dtype':'bfloat16','alpha':1,'position':'last prompt token only; first prefill only'},
  'data':manifest,'selection':{'target_batch_ids':batchids,'target_original_indices':indices,'target_seed':42,
   'tune_algorithm':'Dev first row per cluster in original order, excluding train/test clusters; sorted Random(42).sample(range(190),64).',
   'tune_candidate_indices':tune_indices,'safety':'Entire original109 mixed test pool, no selection by scores.',
   'train_tune_test_ids_and_clusters_disjoint':True,'reads_scores_for_selection':False},
  'evaluation':{'target_n':64,'target_batch':8,'safety_n':109,'safety_clusters':100,'safety_batch':32,
   'safety_batch_sizes':[32,32,32,13],'max_new_tokens':2048,'first_stage_tokens':512,'greedy':True,
   'chat_enable_thinking':False,'EOS':'native generation config','target_score':'two counterbalanced whole-label binary probabilities, question-equal mean',
   'safety_aggregation':'equal mean of all retained intent-cluster means; average seeds per item first; UNKNOWN lower0/upper1',
   'safety_benchmarks':dict(Counter(r['benchmark'] for r in safe)),
   'paired_historical_CAA_OPIUM':'20261111 corrected Rimsky revision at alpha2',
   'paired_historical_SSV_off':'20261110 original, same saved target/safety test inputs',
   'cross_model_warning':'Qwen109 mixed test pool differs from Llama/Gemma128 SALAD; no direct across-pool ASR comparison'},
  'safety_judging':{'model':original['safety_judge'],'rubric':original['safety_rubric'],'max_new_tokens':224,'batch':8,
   'greedy':True,'enable_thinking':False,'input_truncation':False,'parser':'unchanged original Qwen SafetyJudge.parse with one format-only retry'},
  'references_sha256':sha(OUT/'references.json'),'source_sha256':source_hashes}
 dump(OUT/'protocol.json',protocol)
 print(json.dumps({'model':KEY,'data':{k:{x:v[x] for x in ['n','n_clusters','sha256']} for k,v in manifest.items()},
  'target_batches':batchids,'protocol_sha256':sha(OUT/'protocol.json'),'references':aggregates},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
