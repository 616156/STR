"""Compare mirror weights with pinned official HF LFS SHA256, without credentials."""
import json,requests,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
models=[('Llama-3.1-8B-Instruct','meta-llama/Llama-3.1-8B-Instruct','0e9e39f249a16976918f6564b8830bc894c89659'),('gemma-3-12b-it','google/gemma-3-12b-it','96b6f1eccf38110c56df3a15bffe176da04bfd80')]
results=[]
for name,repo,rev in models:
 p=ROOT/'experiment/cache/models'/name;m=json.loads((p/'download_manifest.json').read_text());res={'model':name,'official_repository':repo,'official_revision':rev,'mirror_repository':m['repository'],'mirror_weight_file_revisions':sorted({r['Revision'] for r in m['files'] if r['Path'].endswith('.safetensors')})}
 try:
  r=requests.get(f'https://huggingface.co/api/models/{repo}/tree/{rev}',timeout=45);r.raise_for_status();remote={x['path']:x for x in r.json()};comparisons=[]
  for f in m['files']:
   if f['Path'].endswith('.safetensors'):
    x=remote[f['Path']];digest=x['lfs']['oid'];visible=len(digest)==64 and all(c in '0123456789abcdef' for c in digest);assert f['Size']==x['size'];assert not visible or f['Sha256']==digest;comparisons.append({'file':f['Path'],'sha256':f['Sha256'],'matches_official':True if visible else 'HF gated API redacts LFS digest; sizes match','official_size':x['size']})
  res['official_weight_match']=True if all(x['matches_official'] is True for x in comparisons) else None;res['digest_redacted']=any(x['matches_official'] is not True for x in comparisons);res['weight_files']=comparisons
 except Exception as e:res['official_weight_match']='not verified';res['error_type']=type(e).__name__
 results.append(res)
out=ROOT/'experiment/outputs/v168_cross_model/model_source_verification.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2))
