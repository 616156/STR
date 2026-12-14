import sys,json,time,hashlib,concurrent.futures as cf
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from download_comparison_models import request,sha,save,fetch_range,emit
ROOT=Path(__file__).resolve().parents[2]/'experiment/cache/v14_saes_jump'
MODELS=['Llama-3.1-8B-Instruct','Llama-3.2-3B-Instruct','Qwen2.5-7B-Instruct']
jobs=[];large=[];man={}
for name in MODELS:
 repo='Geaming/'+name+'_SAEs';folder=ROOT/name;folder.mkdir(parents=True,exist_ok=True);mp=folder/'manifest.json'
 if mp.exists():j=json.loads(mp.read_text())
 else:
  j=request('https://hf-mirror.com/api/models/'+repo,params={'blobs':'true'}).json();save(mp,j)
 files={x['rfilename']:x for x in j['siblings']};man[name]={'repo':repo,'revision':j['sha'],'layers':{}}
 for layer in [4,12,20]:
  prefix=f'FAST/blocks_{layer}_hook_resid_post_8X_2048_jumprelu';dest=folder/f'layer_{layer}';dest.mkdir(exist_ok=True)
  for leaf in ['cfg.json','sae_weights.safetensors']:
   f=files[prefix+'/'+leaf];target=dest/leaf;url='https://hf-mirror.com/'+repo+'/resolve/'+j['sha']+'/'+prefix+'/'+leaf
   if leaf=='cfg.json':
    if not target.exists():target.write_bytes(request(url).content)
    continue
   expected=f['lfs']['sha256'];size=f['size'];man[name]['layers'][str(layer)]={'path':str(dest),'sha256':expected,'size':size}
   if target.exists() and target.stat().st_size==size and sha(target)==expected:continue
   with request(url,headers={'Range':'bytes=0-0'},stream=True) as r:
    r.raise_for_status();actual=r.url
   parts=[];chunks=dest/'.ranges';chunks.mkdir(exist_ok=True)
   for start in range(0,size,32*1024*1024):
    end=min(size,start+32*1024*1024)-1;p=chunks/f'{start}-{end}';parts.append(p);jobs.append((actual,p,start,end,size))
   large.append((target,expected,size,parts))
save(ROOT/'manifest.json',man);emit(event='start',ranges=len(jobs))
with cf.ThreadPoolExecutor(max_workers=8) as p:
 for i,f in enumerate(cf.as_completed([p.submit(fetch_range,t) for t in jobs]),1):
  f.result()
  if i%8==0:emit(event='progress',done=i,total=len(jobs))
for target,expected,size,parts in large:
 h=hashlib.sha256();temp=target.with_suffix('.partial')
 with temp.open('wb') as out:
  for p in parts:
   with p.open('rb') as inp:
    for b in iter(lambda:inp.read(8*1024*1024),b''):h.update(b);out.write(b)
 assert temp.stat().st_size==size and h.hexdigest()==expected,str(target)
 temp.replace(target)
 for p in parts:p.unlink()
 parts[0].parent.rmdir();emit(event='verified',file=str(target))
save(ROOT/'complete.json',{'status':'READY','models':man})
