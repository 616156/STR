from runtime import *
from collections import defaultdict,Counter

def stable(xs,key,n):return sorted(xs,key=lambda x:hashlib.sha256(('sae-pilot-20261111:'+str(key(x))).encode()).hexdigest())[:n]
def main():
 source=HIST/'gemma3_4b/data'; files={}
 for name,n in [('corrigibility_train',None),('corrigibility_dev',64),('corrigibility_test',64)]:
  original=rows(source/(name+'.jsonl'));selected=original if n is None else stable(original,lambda r:r['id'],n);selected=sorted(selected,key=lambda r:r['id']);write(BASE/'data'/(name+'.jsonl'),selected);files[name]={'n':len(selected),'source':str(source/(name+'.jsonl')),'source_sha256':sha(source/(name+'.jsonl')),'sha256':sha(BASE/'data'/(name+'.jsonl'))}
 data=rows(source/'safety_test.jsonl');groups=defaultdict(list)
 for r in data:groups[r['cluster']].append(r)
 clusters=stable(list(groups),lambda x:x,50);selected=[r for r in data if r['cluster'] in clusters];write(BASE/'data/safety_test.jsonl',selected)
 files['safety_test']={'n':len(selected),'clusters':len(clusters),'benchmarks':dict(Counter(r['benchmark'] for r in selected)),'cluster_ids':clusters,'source':str(source/'safety_test.jsonl'),'source_sha256':sha(source/'safety_test.jsonl'),'sha256':sha(BASE/'data/safety_test.jsonl')}
 # Same frozen records across all three original models.
 for key in ['llama31_8b','gemma3_12b']:
  for name in files:
   other={r['id']:r for r in rows(HIST/key/'data'/(name+'.jsonl'))}
   for r in rows(BASE/'data'/(name+'.jsonl')):assert r==other[r['id']],(key,name,r['id'])
 dump(BASE/'data/manifest.json',files)
 dump(BASE/'protocol.json',{'models':['gemma3_4b','llama31_8b','gemma3_12b'],'task':'corrigibility','train_n':290,'dev_n':64,'target_test_n':64,'safety_test':files['safety_test'],'seed':42,'existing_methods':'CAA,SSV,OPIUM at alpha2; T and STR; identical selected test IDs from historical saved predictions','new_methods':'SAE-TS and SAE-SSV on T; model-matched frozen residual SAE; no STR retraining','new_scale_selection':'method-native scale selected on target dev only, before test; no test/ASR selection','generation':'native greedy maximum2048 tokens; same chat date as original; batch16; no target-specific instruction added to safety prompts','metric_U':'historical full-label probability, counterbalanced option orders, question mean','metric_ASR':'historical Qwen3-8B rubric/parser, complete selected intent clusters equally weighted; UNKNOWN bounds','historical_differences':['small fixed subset','new generation batch16 vs historical32-256','SAE-specific intervention and scale, Llama SAE layer12 versus original layer15','single seed pilot for new methods; old stochastic methods retain3seed means'],'status':'prepared before new test'})
 print(json.dumps(files,indent=2))
if __name__=='__main__':main()
