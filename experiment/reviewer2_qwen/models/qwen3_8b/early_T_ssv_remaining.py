"""Two explicitly assigned T-only helpers while independent STR jobs train."""
from run_experiment import *
def main():
 while not (OUT/'early_T_controller_complete.json').exists():
  first=OUT/'jobs/fit_T_SSV_42.json'
  if first.exists() and read(first).get('state')=='failed':raise RuntimeError('SSV42 failed')
  time.sleep(2)
 done=[];reason=None
 for seed in [43,44]:
  progress=[len(rows(OUT/'tc'/str(s)/'training.jsonl')) for s in [42,43,44]]
  if read(OUT/'phase.json')['phase']!='STR_training' or 190-max(progress)<45:
   reason='Conservative timing guard; leave remaining T jobs to main scheduler';break
  name=f'fit_T_SSV_{seed}';assert not (OUT/'jobs'/(name+'.json')).exists()
  run_jobs([job(name,'controls.py','fit','--which','T','--seed',seed,'--method','SSV',expected=[OUT/'controls'/vector_name('T',seed,'SSV')/'complete.json'])],[3]);done.append(seed)
 dump(OUT/'early_T_ssv_remaining_complete.json',{'completed_seeds':done,'stop_reason':reason,'no_OPIUM_or_S_jobs':True,'time':time.time()})
if __name__=='__main__':main()
