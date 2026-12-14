"""Offline verification against previously saved fixed official Hub metadata."""
from common import *
def main():
 meta=read(CACHE/'hf_model_metadata.json');assert meta['sha']=='093f9f388b31de276ce2de164bdc2081324b9767';results={}
 names={'config.json','generation_config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','chat_template.json','model.safetensors.index.json','model-00001-of-00002.safetensors','model-00002-of-00002.safetensors'}
 for r in meta['siblings']:
  name=r['rfilename']
  if name not in names:continue
  p=MODEL/name;assert p.exists(),name
  if r.get('lfs'):expected=r['lfs']['sha256'];actual=sha(p);algorithm='sha256'
  else:
   data=p.read_bytes();actual=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest();expected=r['blobId'];algorithm='git_blob_sha1'
  results[name]={'algorithm':algorithm,'expected':expected,'actual':actual,'matches':actual==expected};assert actual==expected,name
 dump(OUT/'model_identity.json',results)
 checks={}
 for n in TC_NAMES:
  manifest=read(CACHE/n/'manifest.json')
  for r in manifest:
   if r['path'].endswith('/params.safetensors'):
    actual=sha(CACHE/n/'params.safetensors');expected=r['lfs']['oid'];assert actual==expected;checks[n]={'sha256':actual,'matches':True}
 dump(OUT/'asset_verification.json',{'model_revision':meta['sha'],'model_files':len(results),'transcoders':checks,'offline_cached_official_metadata':True});log('all fixed assets verified')
if __name__=='__main__':main()
