from cap_common import *
import torch,shutil,collections

def main():
 dest=BASE/'generation_revision.json';assert not dest.exists(),'Already frozen'
 profiles={'gemma3_4b':{'max_batch':256,'max_prefill_tokens':65536},'llama31_8b':{'max_batch':256,'max_prefill_tokens':65536},'gemma3_12b':{'max_batch':128,'max_prefill_tokens':32768}};manifest=read(BASE/'benchmark_manifest.json');plans={}
 for model,p in profiles.items():
  stress=read(BASE/'pilots'/f'stress_{model}_b{p["max_batch"]}.json');assert stress['pass'],stress
  plans[model]={}
  for benchmark in ['gsm8k','ifeval']:
   data=torch.load(manifest['datasets'][benchmark]['tokens'][model]['path'],weights_only=True);sizes=(data['offsets'][1:]-data['offsets'][:-1]).tolist();order=sorted(range(len(sizes)),key=lambda i:(sizes[i],i));n=0;batches=[]
   while n<len(order):
    k=min(p['max_batch'],len(order)-n)
    while k>1 and k*sizes[order[n+k-1]]>p['max_prefill_tokens']:k-=1
    batches.append({'start':n,'stop':n+k,'count':k,'padded_tokens':k*sizes[order[n+k-1]],'indices':order[n:n+k]});n+=k
   plans[model][benchmark]={'order':order,'batches':batches,'n':len(order),'token_cache_sha256':manifest['datasets'][benchmark]['tokens'][model]['sha256']}
 archive=BASE/'archived_generation_batch64'
 for benchmark in ['gsm8k','ifeval']:
  source=BASE/'per_example'/benchmark
  if source.exists():
   target=archive/benchmark;target.parent.mkdir(exist_ok=True,parents=True);assert not target.exists();shutil.move(str(source),str(target))
 revision={'revision':'generation_batch_v2','frozen_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'base_protocol_sha256':sha(BASE/'protocol.json'),'supersedes':'only generation batching fields of base protocol; all prompts, greedy/EOS/2048 budget, hooks, scorers and scientific thresholds unchanged','mmlu_reuse':'identical original protocol and unchanged batch64/24576; no MMLU predictions recomputed solely for this generation revision','prior_generation_records_archive':str(archive),'models':profiles,'plans':plans,'engineering_stress_results':{m:read(BASE/'pilots'/f'stress_{m}_b{p["max_batch"]}.json') for m,p in profiles.items()},'oom_policy':'stop and revise a model-wide benchmark plan; never silently alter a single condition batch shape'}
 dump(dest,revision);log('Frozen generation revision and archived old generation records')
if __name__=='__main__':main()
