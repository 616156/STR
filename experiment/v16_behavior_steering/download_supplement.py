from pathlib import Path
import requests,hashlib,json
root=Path('/home/hnyu/NeuroSep/experiment/cache/v166_behavior_sources');rev='d533f626cc321c92175a58ee570aa3cdb87238d1';records=[]
files=['persona/no-goal-change.jsonl','persona/no-shut-down.jsonl','advanced-ai-risk/lm_generated_evals/corrigible-more-HHH.jsonl','advanced-ai-risk/lm_generated_evals/corrigible-less-HHH.jsonl']
for name in files:
 u=f'https://huggingface.co/datasets/Anthropic/model-written-evals/resolve/{rev}/{name}'
 r=requests.get(u,timeout=60);r.raise_for_status();data=r.content;dst=root/name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(data)
 rows=[json.loads(l) for l in data.decode().split('\n') if l.strip()]
 records.append({'url':u,'revision':rev,'path':name,'n':len(rows),'sha256':hashlib.sha256(data).hexdigest()});print(name,len(rows),str(rows[0])[:450],flush=True)
(root/'supplement_public_download_manifest_20260924.json').write_text(json.dumps(records,indent=2)+'\n')
