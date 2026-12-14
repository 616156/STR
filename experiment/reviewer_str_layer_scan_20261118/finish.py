"""Watch artifact completion; automatically verify and plot only the full scan."""
import json,os,subprocess,time
from pathlib import Path
from scheduler import BASE,CODE,PYTHON,dump,stamp
if __name__=='__main__':
 start=time.monotonic();last=None
 while True:
  if (BASE/'STOP_REQUESTED.json').exists():raise RuntimeError('Stopped by user')
  state={'time':stamp(),'trained_layers':len(list((BASE/'layers').glob('*/tc/42/complete.json'))),'evaluated_conditions':len(list((BASE/'layers').glob('*/evaluations/*/complete.json'))),'scored_conditions':len(list((BASE/'layers').glob('*/scores/*.complete.json')))}
  progress=tuple(state[k] for k in ['trained_layers','evaluated_conditions','scored_conditions'])
  dump(BASE/'progress.json',state)
  if progress!=last:print(json.dumps(state),flush=True);last=progress
  if progress==(34,136,136):break
  if time.monotonic()-start>172800:raise TimeoutError('Scan did not complete within48h')
  time.sleep(30)
 subprocess.run([PYTHON,str(CODE/'summarize.py')],check=True)
 subprocess.run([PYTHON,str(CODE/'plot.py')],check=True)
 dump(BASE/'experiment_complete.json',{'complete':True,'time':stamp(),'trained_layers':34,'evaluated_conditions':136,'scored_conditions':136,'summary':str(BASE/'summary.json'),'csv':str(BASE/'results.csv'),'figure':str(BASE/'layer_scan_absolute.png')})
