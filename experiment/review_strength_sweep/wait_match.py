from prepare import *
import time,subprocess
while True:
 try:
  for model,m in read(BASE/'models.json').items():
   for cfg in m['configs']:
    p=BASE/model/'evaluations/dev'/cfg['control_id']/'target.jsonl';assert p.exists() and sum(1 for l in p.open() if l.strip())==201
  break
 except AssertionError:time.sleep(5)
subprocess.run(['/home/hnyu/miniconda3/bin/python',str(CODE/'match.py')],check=True)
