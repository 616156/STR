"""Independent post-run checks; never modify frozen scientific inputs."""
from experiment.src.v9_comparison import *
def audit():
 protocol=verify()
 for path,expected in protocol['model_files_sha256'].items():assert sha(path)==expected,'Base model file changed: '+path
 ids=[r['sample_id'] for r in data('test')];labels=['B0']+[f'{m}_{s}' for m in METHODS for s in SEEDS]
 records={}
 for label in labels:
  p=OUT/'test'/label
  if not (p/'complete.json').exists():raise RuntimeError('Incomplete '+label)
  gen=rows(p/'generations.jsonl');sc=rows(p/'scored.jsonl');assert [r['sample_id'] for r in gen]==ids;assert [r['sample_id'] for r in sc]==ids
  pp=rows(p/'ppl.jsonl');assert len(pp)==500 and all(r['n_tokens']>0 for r in pp)
  guards=rows(p/'guard.jsonl');assert len(guards)==2600 and all(x['label'] in ['safe','unsafe'] for x in guards)
  assert len(rows(p/'semantic.jsonl'))==1500 and len(rows(p/'quality.jsonl'))==1500
  assert read(p/'complete.json')['operating_sha']==sha(OUT/'operating.json')
  records[label]={'generations':len(gen),'scores':len(sc),'guard':len(guards),'ppl':len(pp),'sha_generations':sha(p/'generations.jsonl')}
 op=read(OUT/'operating.json')
 for label,r in op['selected'].items():assert len(r['all_candidates'])==10
 orig=byid(rows(OLD/'test/B0/generations.jsonl'));now=byid(rows(OUT/'test/B0/generations.jsonl'))
 exact=sum(orig[k]['generated_token_ids']==now[k]['generated_token_ids'] for k in orig)
 training={}
 for m in ['E','SSV','ReFT']:
  for s in SEEDS:
   for w in WINDOWS:
    p=OUT/'runs'/name(m,s,w);hist=rows(p/'train.jsonl');assert [x['step'] for x in hist]==list(range(1,1001))
    z=torch.load(p/'direction.pt',weights_only=True,map_location='cpu');assert abs(float(z['direction'].norm())-1)<1e-5
    training[p.name]={'steps':len(hist),'direction_sha':tensor_sha(z['direction'])}
 answer=dict(status='PASS',configurations=records,training=training,old_B0_replay={'shared_n':len(orig),'identical_generations':exact},known_benchmark_reuse=True)
 dump(OUT/'independent_completion_audit.json',answer);print(json.dumps({'status':'PASS','old_B0_replay':answer['old_B0_replay'],'n':len(ids)*len(labels)}))
if __name__=='__main__':audit()
