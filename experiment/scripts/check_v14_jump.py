import sys,time,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiment.src.v14_common import *
from experiment.src.v14_model import SAE
from experiment.src.v14_train import fidelity
class Stub:
 def __init__(self,name):self.name=name;self._sae=None
 def sae(self,l):self._sae=SAE(self.name,l,root=ROOT/'experiment/cache/v14_saes_jump');return self._sae
while not (ROOT/'experiment/cache/v14_saes_jump/complete.json').exists():time.sleep(10)
out={}
for m in cfg()['models']:
 z=torch.load(modeldir(m)/'features.pt',map_location='cpu',weights_only=True);out[m]={}
 for l in cfg()['layers']:
  r=Stub(m);out[m][str(l)]=fidelity(r,z,l);print(m,l,out[m][str(l)],flush=True);del r;torch.cuda.empty_cache()
dump(OUT/'audit/sae_jump_fidelity_precheck.json',out)
