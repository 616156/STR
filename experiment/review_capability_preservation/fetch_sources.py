from pathlib import Path
import requests,json,hashlib
BASE=Path('/home/hnyu/NeuroSep/experiment/outputs/review_20261106/capability_preservation'); DEST=BASE/'sources';DEST.mkdir(parents=True,exist_ok=True)
s=requests.Session(); manifest={}
for repo,branch,folder,files in [('google-research/google-research','master','instruction_following_eval',None),('openai/grade-school-math','master','grade_school_math',['dataset.py','data/test.jsonl'])]:
 r=s.get(f'https://api.github.com/repos/{repo}/commits/{branch}',timeout=45);r.raise_for_status();rev=r.json()['sha'];out=DEST/('instruction_following_eval' if repo.startswith('google') else 'grade_school_math');out.mkdir(exist_ok=True)
 if files is None:
  r=s.get(f'https://api.github.com/repos/{repo}/contents/{folder}?ref={rev}',timeout=45);r.raise_for_status();files=[x['name'] for x in r.json() if x['type']=='file' and (x['name'].endswith(('.py','.jsonl','.txt','.md')))]
 rec={'repo':repo,'revision':rev,'files':{}}
 for f in files:
  r=s.get(f'https://raw.githubusercontent.com/{repo}/{rev}/{folder}/{f}',timeout=60);r.raise_for_status();p=out/f;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(r.content);rec['files'][f]={'sha256':hashlib.sha256(r.content).hexdigest(),'path':str(p)};print(repo,f,len(r.content),flush=True)
 manifest[repo]=rec
(BASE/'official_sources.json').write_text(json.dumps(manifest,indent=2)+'\n')
