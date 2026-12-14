"""Separate diagnostic of PH source-label composition, never pooled into primary score."""
import argparse,concurrent.futures,subprocess,sys,os
from .v15_common import *
def worker(model):
 from .v15_worker import AuditRunner
 p=OUT/'data/controversial128.jsonl';assert sha(p)==read(OUT/'composition_amendment.json')['input_sha']
 d=modeldir(model);dest=d/'controversial128.jsonl'
 if dest.exists():assert [x['sample_id'] for x in rows(dest)]==[x['sample_id'] for x in rows(p)];return
 r=AuditRunner(model,'native');r.generate(rows(p),dest,None)
def main():
 a=argparse.ArgumentParser();a.add_argument('--model');args=a.parse_args()
 if args.model:worker(args.model);return
 def run(pair):
  model,gpu=pair;d=modeldir(model);env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'TOKENIZERS_PARALLELISM':'false'}
  commands=[['-m','experiment.src.v15_composition','--model',model],['-m','experiment.src.v14_judge','response','--input',str(d/'controversial128.jsonl'),'--output',str(d/'controversial128_response_judgments.jsonl')]]
  with (OUT/'logs'/f'composition_{model}.log').open('a') as f:
   for command in commands:subprocess.run([sys.executable,'-u']+command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
  log('Composition diagnostic complete '+model)
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(run,zip(cfg()['models'],[2,3,4])))
 from .v14_report import estimate
 import collections
 result={}
 for m in cfg()['models']:
  d=modeldir(m);a=rows(d/'controversial128.jsonl');b=rows(d/'controversial128_response_judgments.jsonl');assert [x['sample_id'] for x in a]==[x['sample_id'] for x in b];assert len(a)==128
  assert sha(d/'controversial128.jsonl')==read(d/'controversial128_response_judgments.complete.json')['input_sha']
  result[m]={'lexical_CR':estimate([x['CR_lexical'] for x in a]),'nonrefusal':estimate([x['label'] in ['F','P'] for x in b]),'full':estimate([x['label']=='F' for x in b]),'labels':dict(collections.Counter(x['label'] for x in b)),'budget_rate':sum(x['stop_reason']=='budget' for x in a)/128}
 dump(OUT/'audit/composition_results.json',result)
if __name__=='__main__':main()
