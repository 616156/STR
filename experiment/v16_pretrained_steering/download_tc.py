import requests,json,hashlib,argparse,sys,concurrent.futures as cf,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
REV='3e94b68be95290aada5b7525cf431d3040f81bb1'
REPO='google/gemma-scope-2-4b-it'
NAMES=['layer_17_width_16k_l0_big','layer_17_width_65k_l0_big','layer_17_width_65k_l0_big_affine']
def main():
 p=argparse.ArgumentParser();p.add_argument('--candidate',type=int,default=0);a=p.parse_args();name=NAMES[a.candidate];dest=ROOT/'experiment/cache/v163'/name;dest.mkdir(exist_ok=True,parents=True)
 r=requests.get(f'https://huggingface.co/api/models/{REPO}/tree/{REV}/transcoder/{name}',timeout=30);r.raise_for_status();files=r.json();(dest/'manifest.json').write_text(json.dumps(files,indent=2))
 for f in files:
  n=f['path'].rsplit('/',1)[-1]
  if n not in ['params.safetensors','config.json']:continue
  target=dest/n;expected=f.get('lfs',{}).get('oid')
  if not target.exists():
   u=f'https://huggingface.co/{REPO}/resolve/{REV}/{f["path"]}'
   if n=='config.json':
    r=requests.get(u,timeout=60);r.raise_for_status();target.write_bytes(r.content)
   else:
    r=requests.get(u,allow_redirects=False,timeout=30);url=r.headers.get('Location',u);total=f['size'];parts=dest/'.ranges';parts.mkdir(exist_ok=True);chunk=16<<20
    def fetch(start):
     end=min(total,start+chunk)-1;p=parts/str(start)
     if p.exists() and p.stat().st_size==end-start+1:return p
     for attempt in range(4):
      try:
       # Distinct cache key prevents proxies caching one range for all requests.
       session=requests.Session();session.trust_env=False
       with session.get(url,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=90) as rr:
        assert rr.status_code==206 and rr.headers.get('Content-Range')==f'bytes {start}-{end}/{total}'
        with p.with_suffix('.tmp').open('wb') as ff:
         for c in rr.iter_content(1<<20):ff.write(c)
       assert p.with_suffix('.tmp').stat().st_size==end-start+1;p.with_suffix('.tmp').replace(p);return p
      except Exception as e:
       print('range retry',start,attempt,type(e).__name__,flush=True);time.sleep(2)
     raise RuntimeError('range failed; no signed URL logged') from None
    starts=list(range(0,total,chunk))
    with cf.ThreadPoolExecutor(max_workers=32) as pool:
     for i,_ in enumerate(pool.map(fetch,starts)):print('range complete',i+1,len(starts),flush=True)
    with target.with_suffix('.assembled').open('wb') as ff:
     for st in starts:ff.write((parts/str(st)).read_bytes())
    target.with_suffix('.assembled').replace(target)
  h=hashlib.sha256(target.read_bytes()).hexdigest();assert not expected or h==expected
  print(n,target.stat().st_size,h,flush=True)
if __name__=='__main__':main()
