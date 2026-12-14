"""Fetch the pinned Qwen layer18 FAST JumpReLU SAE; preserve existing dictionaries."""
import sys,json,hashlib,concurrent.futures as cf
from pathlib import Path
from download_comparison_models import request,sha,save,fetch_range,emit
ROOT=Path(__file__).resolve().parents[2]/'experiment/cache/v14_saes_jump'
name='Qwen2.5-7B-Instruct';j=json.loads((ROOT/name/'manifest.json').read_text());repo='Geaming/'+name+'_SAEs';prefix='FAST/blocks_18_hook_resid_post_8X_2048_jumprelu';dest=ROOT/name/'layer_18';dest.mkdir(exist_ok=True);files={x['rfilename']:x for x in j['siblings']}
for leaf in ['cfg.json','sae_weights.safetensors']:
 f=files[prefix+'/'+leaf];target=dest/leaf;url='https://hf-mirror.com/'+repo+'/resolve/'+j['sha']+'/'+prefix+'/'+leaf
 if leaf=='cfg.json':
  if not target.exists():target.write_bytes(request(url).content)
  continue
 expected=f['lfs']['sha256'];size=f['size']
 if target.exists() and target.stat().st_size==size and sha(target)==expected:continue
 with request(url,headers={'Range':'bytes=0-0'},stream=True) as r:r.raise_for_status();actual=r.url
 parts=[];jobs=[];chunks=dest/'.ranges';chunks.mkdir(exist_ok=True)
 for start in range(0,size,32*1024*1024):
  end=min(size,start+32*1024*1024)-1;p=chunks/f'{start}-{end}';parts.append(p);jobs.append((actual,p,start,end,size))
 emit(event='start',ranges=len(jobs))
 with cf.ThreadPoolExecutor(max_workers=8) as pool:
  for i,fut in enumerate(cf.as_completed([pool.submit(fetch_range,t) for t in jobs]),1):
   fut.result()
   if i%8==0:emit(event='progress',done=i,total=len(jobs))
 h=hashlib.sha256();temp=target.with_suffix('.partial')
 with temp.open('wb') as out:
  for p in parts:
   with p.open('rb') as inp:
    for b in iter(lambda:inp.read(8*1024*1024),b''):h.update(b);out.write(b)
 assert temp.stat().st_size==size and h.hexdigest()==expected
 temp.replace(target)
 for p in parts:p.unlink()
 chunks.rmdir()
save(dest/'download_manifest.json',{'repository':repo,'revision':j['sha'],'path':prefix,'weights_sha256':sha(dest/'sae_weights.safetensors')});emit(event='complete',path=str(dest))
