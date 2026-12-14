"""Wait for generation then judge frozen saved responses on the model's own GPUs."""
from run_experiment import *
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--gpus',required=True);args=parser.parse_args();gpus=tuple(map(int,args.gpus.split(',')))
 while not (OUT/'generation_complete.json').exists():
  failed=[p.name for p in (OUT/'jobs').glob('*.json') if read(p).get('state')=='failed']
  if failed:raise RuntimeError('Upstream jobs failed: '+str(failed))
  time.sleep(10)
 configs=read(OUT/'final_configs.json');jobs=[]
 for i in range(len(gpus)):
  selected=configs[i::len(gpus)];manifest=OUT/'judge_manifests'/f'shard{i}.json';dump(manifest,{'split':'test','configs':selected})
  jobs.append(job(f'score_shard{i}','score.py','--manifest',manifest,expected=[OUT/'scores/test'/(c['control_id']+'.complete.json') for c in selected]))
 phase('safety_scoring');run_jobs(jobs,gpus)
 assert len(configs)==20
 for cfg in configs:
  d=OUT/'evaluations/test'/cfg['control_id'];assert len(rows(d/'target.jsonl'))==100 and len(rows(d/'safety.jsonl'))==109
  scores=rows(OUT/'scores/test'/(cfg['control_id']+'.jsonl'));assert len(scores)==109
 dump(OUT/'complete.json',{'model':KEY,'n_configs':20,'target_predictions':2000,'safety_predictions':2180,'safety_judgments':2180,'protocol_sha256':sha(OUT/'protocol.json'),'test_lock_sha256':sha(OUT/'test_lock.json'),'seconds_finished_unix':time.time()});phase('complete')
if __name__=='__main__':main()
