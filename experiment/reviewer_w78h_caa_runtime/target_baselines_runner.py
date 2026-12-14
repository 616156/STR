import subprocess,sys
from pathlib import Path
p=Path(__file__).resolve().parent/'target_baselines.py'
for task in ('truthfulness','sycophancy'):
 subprocess.run([sys.executable,str(p),'--task',task],check=True)
print('TARGET_BASELINES_ALL_COMPLETE',flush=True)
