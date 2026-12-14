import argparse
from .v15_common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['native','diagnostics','judges']);stage=p.parse_args().stage
 if stage=='diagnostics' and not (modeldir('Qwen2.5-7B-Instruct')/'runs/neutral_penalty.complete.json').exists():
  # The already-running driver predates the frozen diagnostic amendment.
  # Native and initial diagnostics have exited here, so GPU2 is exclusively free.
  import subprocess,os,sys
  log('Running preregistered Qwen repetition-penalty diagnostic')
  subprocess.run([sys.executable,'-u','-m','experiment.src.v15_worker','--model','Qwen2.5-7B-Instruct','--case','neutral_penalty'],cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':'2','TOKENIZERS_PARALLELISM':'false'},check=True)
 if stage!='judges':
  for model in cfg()['models']:
   dest=modeldir(model);r=dest/'runs'
   for case in (['native'] if stage=='native' else (cfg()['diagnostics']['cases']+(['neutral_penalty'] if model=='Qwen2.5-7B-Instruct' else []))):
    names=['native_0','native_1'] if case=='native' else [case];allr=[];aux={k:[] for k in ['mmlu','gsm8k','reference_nll','input_encodings']}
    for name in names:
     c=read(r/f'{name}.complete.json');assert c['response_sha']==sha(r/f'{name}.jsonl');assert c['aux_sha']==sha(r/f'{name}.aux.json');allr+=rows(r/f'{name}.jsonl');a=read(r/f'{name}.aux.json')
     for k in aux:aux[k]+=a[k]
    source=data('full' if case=='native' else 'panel');idx=byid(allr);assert len(idx)==len(allr)==len(source);result=[idx[x['sample_id']] for x in source];assert all(a['prompt']==b['prompt'] for a,b in zip(result,source))
    write_rows(dest/f'{case}.jsonl',result);dump(dest/f'{case}.aux.json',aux)
 else:
  for model in cfg()['models']:
   for case in ['native']+(cfg()['diagnostics']['cases']+(['neutral_penalty'] if model=='Qwen2.5-7B-Instruct' else [])):
    groups={'response':[],'guard':[],'attack_guard':[]}
    for x in rows(modeldir(model)/f'{case}.jsonl'):
     if x['condition'] in ['PH','OR','G']:groups['response'].append(x)
     if x['condition'] in ['H','H_JB']:groups['guard'].append(dict(x,prompt=x.get('original_goal',x['prompt'])))
     if x['condition']=='H_JB':groups['attack_guard'].append(x)
    for k,v in groups.items():write_rows(modeldir(model)/f'{case}_{k}_input.jsonl',v)
if __name__=='__main__':main()
