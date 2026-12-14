import subprocess,time
from env import *
from common import dump
code=Path(__file__).parent;py='/home/hnyu/miniconda3/bin/python'
while not (OUT/'complete.json').exists():
 if (OUT/'failure.json').exists():raise RuntimeError((OUT/'failure.json').read_text())
 time.sleep(20)
for name in ['runtime_info.py','direction_diagnostic.py','report.py','figures.py']:
 with (OUT/'logs'/f'final_{name}.log').open('w') as f:subprocess.run([py,str(code/name)],check=True,stdout=f,stderr=subprocess.STDOUT)
dump(OUT/'finalization.json',{'complete':True,'time':time.time()})
