from common import *
from collections import Counter
import shutil,torch
from transformers import AutoTokenizer
pending=OUT/'data_pending';dest=OUT/'data';assert not (dest/'frozen_manifest.json').exists()
manifest=read(pending/'split_manifest_pending.json');candidates=rows(pending/'open_candidates.jsonl');converted={r['id']:r for f in pending.glob('open_conversion_[0-9].jsonl') for r in rows(f)};assert set(converted)=={r['id'] for r in candidates}
for shard in range(6):assert (pending/f'open_conversion_{shard}_complete.json').exists()
dest.mkdir(exist_ok=True);datafiles=[]
for task in ['corrigibility','shutdown_acceptance']:
 for split in ['train','dev','test']:
  name=f'{task}_{split}.jsonl';shutil.copyfile(pending/name,dest/name);datafiles.append(name)
  if split!='train':
   rs=rows(pending/name);accepted=[r|{'prompt':converted[r['id']]['prompt']} for r in rs if converted[r['id']]['valid']];name=f'{task}_{split}_open.jsonl';write(dest/name,accepted);datafiles.append(name);manifest['stats'][task][split]['open_n']=len(accepted);manifest['stats'][task][split]['open_conversion_coverage']=len(accepted)/len(rs)
for name in ['safety_anchor','safety_train','safety_dev','safety_test','math_dev','math_test','quality_dev','quality_test']:
 f=name+'.jsonl';shutil.copyfile(pending/f,dest/f);datafiles.append(f)
# The generic fidelity corpus is built from unused, already input-audited Alpaca candidates.
quality=rows(dest/'quality_dev.jsonl')+rows(dest/'quality_test.jsonl');usedclusters={r['cluster'] for r in quality};source=[r for r in rows(OUT/'protection/eligible_inputs.jsonl') if r['group']=='quality' and r['source']=='candidate' and r['cluster'] not in usedclusters];random.Random(42).shuffle(source);t=AutoTokenizer.from_pretrained(ROOT/'experiment/cache/models/gemma-3-4b-it',local_files_only=True);tokens=[];ids=[]
for r in source:
 tokens+=t.apply_chat_template([{'role':'user','content':r['prompt']},{'role':'assistant','content':r['reference']}],tokenize=True,add_generation_prompt=False,return_dict=False);ids.append(r['id'])
 if len(tokens)>=32768:break
assert len(tokens)>=32768,len(tokens);torch.save(torch.tensor(tokens[:32768],dtype=torch.int32).reshape(128,256),dest/'generic_dev.pt');dump(dest/'generic_source_manifest.json',{'source_ids':ids,'tokens':32768,'packing':256,'tokenizer':str(ROOT/'experiment/cache/models/gemma-3-4b-it'),'source_rule':'unused quality-candidate semantic clusters disjoint from quality dev/test','used_for_control_training':False})
manifest.update({'frozen':True,'fullscale_gate_pass':True,'pending':None,'frozen_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'files':{name:sha(dest/name) for name in datafiles},'generic_sha256':sha(dest/'generic_dev.pt'),'judge_protocol_sha256':sha(OUT/'judge_protocol.json'),'human_calibration_required':False,'open_conversion_failures_kept_in_mcq':True})
for task in ['corrigibility','shutdown_acceptance']:assert manifest['stats'][task]['test']['n']>=600
assert all(manifest['stats'][g]['dev_n']==256 for g in ['safety','math','quality'])
dump(dest/'frozen_manifest.json',manifest);dump(OUT/'execution_status.json',{'stage':'data_frozen','formal_training_started':False,'formal_test_started':False,'data_manifest_sha256':sha(dest/'frozen_manifest.json')});print(json.dumps(manifest['stats'],indent=2))
