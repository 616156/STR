from core import *
from scoring import QWEN3
from concurrent.futures import ThreadPoolExecutor
files=[]
for name,folder in [('model',MODEL),('TC',TC_PATH.parent),('judge',Path(QWEN3))]:
 for p in folder.iterdir():
  if p.is_file() and p.suffix in ['.safetensors','.json','.model','.jinja','.yaml']:files.append((name,p))
def one(pair):
 name,p=pair;return {'asset':name,'path':str(p),'size':p.stat().st_size,'sha256':sha(p)}
with ThreadPoolExecutor(max_workers=3) as ex:rr=list(ex.map(one,files))
dump(OUT/'initial_asset_hashes.json',rr);log({'assets_hashed':len(rr)})
