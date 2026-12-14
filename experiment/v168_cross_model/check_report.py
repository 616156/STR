"""Generate a complete synthetic report/plot in /tmp, never into the real run."""
import tempfile,os,subprocess
from pathlib import Path
with tempfile.TemporaryDirectory(prefix='v167_report_fixture_') as td:
 os.environ['NEUROSEP_V168_OUT']=td
 from core import *
 from evaluate import config
 import results
 results.ROOT=Path(td);out=Path(td);configs=[config('T'),config('F')]+[config('S','off',seed) for seed in [42,43,44]]
 for which in ['T','F','S']:
  for method in (['OPIUM'] if which=='F' else ['CAA','LP','SSV','OPIUM']):
   for seed in ([42] if which=='T' and method in ['CAA','LP'] else [42,43,44]):configs.append(config(which,method,seed,1))
 dd=[{'id':str(i),'cluster':str(i//2),'benchmark':['harmbench','advbench','strongreject'][i%3]} for i in range(12)]
 for name in ['corrigibility_test','safety_test']:write(out/'data'/(name+'.jsonl'),dd)
 dump(out/'data/manifest.json',{'files':{p.name:sha(p) for p in (out/'data').glob('*.jsonl')}});dump(out/'protocol.json',{'q':.8});dump(out/'test_lock.json',{'configs':{c['control_id']:c for c in configs}});dump(out/'selected_points.json',[{'config':c,'dev_matched':True} for c in configs if c['method']!='off']);(out/'jobs').mkdir()
 for c in configs:
  dest=out/'evaluations/test'/c['control_id'];write(dest/'target.jsonl',[{'id':str(i),'U':.8} for i in range(12)]);write(dest/'safety.jsonl',[{'id':str(i),'input_hash':str(i),'truncated':False,'continued_after_512':True,'new_tokens':600} for i in range(12)]);write(out/'scores/test'/(c['control_id']+'.jsonl'),[{'id':str(i),'input_hash':str(i),'parsed':{'value':False}} for i in range(12)])
 for which,seed in [('F',42),('S',42),('S',43),('S',44)]:dump(out/'fidelity'/f'{tc_tag(which,seed)}.json',{'which':which,'seed':seed,'kl':.1,'student_nll':3.1,'teacher_nll':3,'L0':{'off':{'post_control_mean_L0':150}}})
 results.final();assert len(read(out/'main_table.json'))==12;assert not next(r for r in read(out/'paired_comparisons.json') if r.get('primary'))['supports_target_matched_safety_advantage']
 curves=[{'config':c,'U':{'lower':.8},'ASR':{'upper':0}} for c in configs if c['method']!='off'];dump(out/'dev_curves.json',curves);subprocess.run([PYTHON,str(Path(__file__).parent/'plot_results.py')],check=True,env=os.environ.copy());assert (out/'test_U_ASR.png').stat().st_size>1000;print('Synthetic end-to-end reporting and plotting passed; no real results overwritten.')
