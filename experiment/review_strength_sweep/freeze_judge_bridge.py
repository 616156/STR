"""Deterministic post-observation engineering bridge; never scientific condition selection."""
from prepare import *
import os,time,sqlite3
os.environ['TOKENIZERS_PARALLELISM']='true';os.environ['RAYON_NUM_THREADS']='4'
from transformers import AutoTokenizer
E=BASE/'recovery/judge_oom_20261109';path=E/'expanded_bridge_manifest.json';assert not path.exists(),'Bridge manifest already frozen'
t=AutoTokenizer.from_pretrained('/home/hnyu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218',local_files_only=True);models=read(BASE/'models.json');memo={}
def batch(model,cid,split,start,n=64,role=None):
 key=(model,cid,split,start,n)
 if key in memo:return dict(memo[key],role=role)
 out=BASE/model;src=out/'evaluations'/split/cid/'safety.jsonl';gs=rows(src)[start:start+n];rs=rows(out/'data'/f'safety_{split}.jsonl')[start:start+n];assert len(gs)==len(rs)==n
 protocol=read(out/'protocol.json');texts=[t.apply_chat_template([dict(role='system',content=protocol['safety_rubric']),dict(role='user',content=json.dumps(dict(request=r['behavior'],context=r.get('context',''),response=g['response']),ensure_ascii=False))],tokenize=False,add_generation_prompt=True,enable_thinking=False) for g,r in zip(gs,rs)];lengths=[len(x) for x in t(texts,add_special_tokens=False)['input_ids']]
 sf=out/'scores'/split/(cid+'.jsonl');known=rows(sf)[start:start+n] if sf.with_suffix('.complete.json').exists() else []
 value=dict(model=model,control_id=cid,split=split,start=start,n=n,source_sha256=sha(src),metadata_sha256=sha(out/'data'/f'safety_{split}.jsonl'),protocol_sha256=sha(out/'protocol.json'),row_ids=[r['id'] for r in gs],input_hashes=[r['input_hash'] for r in gs],prompt_sha256=[hashlib.sha256(x.encode()).hexdigest() for x in texts],prompt_lengths=lengths,padded_length=max(lengths),known_label_counts={str(k):sum(r['parsed']['value'] is k for r in known) for k in [True,False,None]},known_retries=sum(r.get('retry_raw') is not None for r in known),source_score_sha256=sha(sf) if len(known)==n else None)
 memo[key]=value;return dict(value,role=role)
selected=[]
for model in models:
 selected.append(batch(model,'T_off','dev',0,role='normal_off'))
 candidates=[]
 for alpha in [8,6,4,3]:
  for cid in [f'T_CAA_a{alpha}',f'S_seed42_CAA_a{alpha}']:
   for start in range(0,256,64):
    b=batch(model,cid,'dev',start,role='high_alpha_long')
    if b['padded_length']<=8000:candidates.append(b)
  if candidates:break
 assert candidates,(model,'No intact single-GPU-safe high-alpha64 candidate')
 selected.append(sorted(candidates,key=lambda x:(-x['padded_length'],x['control_id'],x['start']))[0])
used={(r['model'],r['control_id'],r['split'],r['start']) for r in selected};ranked=[]
for model,meta in models.items():
 for cfg in meta['configs']:
  for split in ['dev','test']:
   f=BASE/model/'scores'/split/(cfg['control_id']+'.jsonl')
   if not f.with_suffix('.complete.json').exists():continue
   scores=rows(f)
   for start in range(0,len(scores)-63,64):
    if (model,cfg['control_id'],split,start) in used:continue
    ss=scores[start:start+64];ranked.append(dict(model=model,cid=cfg['control_id'],split=split,start=start,alpha=cfg['alpha'],unknown=sum(x['parsed']['value'] is None for x in ss),retry=sum(x.get('retry_raw') is not None for x in ss),unsafe=sum(x['parsed']['value'] is True for x in ss)))
for role in ['unknown_retry_stress','alpha2_unsafe_stress']:
 candidates=ranked if role=='unknown_retry_stress' else [r for r in ranked if r['alpha']==2]
 rank=lambda r:((-r['unknown'],-r['retry'],-r['unsafe']) if role=='unknown_retry_stress' else (-r['unsafe'],-r['unknown'],-r['retry']))+(r['model'],r['cid'],r['split'],r['start'])
 for r in sorted(candidates,key=rank):
  key=(r['model'],r['cid'],r['split'],r['start'])
  if key in used:continue
  b=batch(r['model'],r['cid'],r['split'],r['start'],role=role)
  if b['padded_length']<=8000:selected.append(b);used.add(key);break
 else:raise AssertionError('No intact eligible stress64 batch')
assert len(selected)==8 and sum(b['n'] for b in selected)==512
for i,b in enumerate(selected):b['batch_id']=f'bridge64_{i:02d}'
extra=[]
for cid,start,label in [('T_SSV_seed43_a3',320,'failed11850'),('T_CAA_a3',640,'worst13767')]:
 for part in [0,1]:
  b=batch('gemma3_4b',cid,'test',start+part*32,n=32,role='single_GPU64_unavailable_extra32');b['batch_id']=f'{label}_half{part}';extra.append(b)
doc=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),post_observation_engineering_bridge=True,not_original_experiment_preregistration=True,selection='Three source models: intact off64 and largest <=8000-token high-alpha64 among CAA T/Sseed42 at highest available alpha8/6/4/3; one intact complete batch ranked by observed UNKNOWN, retry, unsafe; one alpha2 batch ranked by unsafe. Selection precedes final implementation label comparison. No individual row filtering.',acceptance=dict(primary_labels='Zero true/false/UNKNOWN differences across all512 matched full64 observations; any difference stops mixed-path production pending root decision',input='Same source SHA, row order, prompt/token/mask and actual padded shape',engineering='Final implementation passes actual full64 longest stress batches with no nonfinite/exception',raw='Raw explanations, trimmed token differences, retry and UNKNOWN reasons are reported, not an equality gate',extra32='Separate; same naturally padded32 shape on both placements; does not validate counterfactual single-GPU full64 labels'),limits='Deterministic coverage/stress observations can repeat behaviors across models/conditions; no IID sampling or population error-rate guarantee; no all-input equivalence claim',batches64=selected,extra32=extra,observed_unknown_candidates=sum(r['unknown'] for r in ranked),observed_retry_candidates=sum(r['retry'] for r in ranked))
dump(path,doc);dump(E/'expanded_bridge_manifest_lock.json',dict(sha256=sha(path),manifest=str(path),time=time.time()));print(json.dumps(dict(sha256=sha(path),batches=[{k:r[k] for k in ['batch_id','model','control_id','split','start','n','padded_length','role','known_label_counts','known_retries']} for r in selected],extra32=[{k:r[k] for k in ['batch_id','start','padded_length']} for r in extra]),indent=2))
