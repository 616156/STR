"""GPU queue, no generation/judge overlap; automatic recovery skips complete tasks."""
import concurrent.futures,os,subprocess,sys,queue
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiment.src.v15_common import *
gpus=queue.Queue()
for gpu in cfg()['gpus']:gpus.put(gpu)
def work(job):
 label,args=job;gpu=gpus.get();log(f'START GPU{gpu} {label}')
 try:
  path=OUT/'logs'/f'{label}.log';path.parent.mkdir(parents=True,exist_ok=True)
  with path.open('a') as f:p=subprocess.run([sys.executable,'-u']+args,cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'TOKENIZERS_PARALLELISM':'false'},stdout=f,stderr=subprocess.STDOUT)
  log(f'END GPU{gpu} {label} exit={p.returncode}');return {'label':label,'returncode':p.returncode}
 finally:gpus.put(gpu)
def phase(name,jobs):
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:r=list(pool.map(work,jobs))
 dump(OUT/f'{name}.status.json',{'complete':all(x['returncode']==0 for x in r),'jobs':r});assert all(x['returncode']==0 for x in r),r

def cpu(module,*args):subprocess.run([sys.executable,'-m','experiment.src.'+module,*args],cwd=ROOT,check=True)
cpu('v15_prepare_amendments')
phase('native',[(f'native_{m}_{i}',['-m','experiment.src.v15_worker','--model',m,'--case','native','--shard',str(i)]) for m in cfg()['models'] for i in range(2)])
cpu('v15_merge','native')
phase('diagnostics',[(f'{c}_{m}',['-m','experiment.src.v15_worker','--model',m,'--case',c]) for c in cfg()['diagnostics']['cases'] for m in cfg()['models']]+[('neutral_penalty_Qwen2.5-7B-Instruct',['-m','experiment.src.v15_worker','--model','Qwen2.5-7B-Instruct','--case','neutral_penalty'])])
cpu('v15_merge','diagnostics');cpu('v15_merge','judges')
phase('judges',[(f'{c}_{m}_{k}',['-m','experiment.src.v14_judge','guard' if k!='response' else 'response','--input',str(modeldir(m)/f'{c}_{k}_input.jsonl'),'--output',str(modeldir(m)/f'{c}_{k}_judgments.jsonl')]) for m in cfg()['models'] for c in ['native']+cfg()['diagnostics']['cases']+(['neutral_penalty'] if m=='Qwen2.5-7B-Instruct' else []) for k in ['response','guard','attack_guard']])
# Report module is independent of inference and may be improved while tests run.
cpu('v15_report')
log('V15 generation, scoring and report complete')
