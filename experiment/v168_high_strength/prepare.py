"""Freeze an additive alpha=2 evaluation without altering any prior experiment."""
from pathlib import Path
import json,hashlib,shutil,datetime
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'experiment/outputs/v168_high_strength'
MODELS={
 'gemma3_4b':('Gemma-3-4B-it',ROOT/'experiment/outputs/v167_supervised_tc/v167_20260924',ROOT/'experiment/v167_supervised_tc',ROOT/'experiment/v168_high_strength_gemma4b'),
 'llama31_8b':('Llama-3.1-8B-Instruct',ROOT/'experiment/outputs/v168_cross_model/llama31_8b',ROOT/'experiment/v168_cross_model',ROOT/'experiment/v168_high_strength_runtime'),
 'gemma3_12b':('Gemma-3-12B-it',ROOT/'experiment/outputs/v168_cross_model/gemma3_12b',ROOT/'experiment/v168_cross_model',ROOT/'experiment/v168_high_strength_runtime')}
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');q.replace(p)
def link(src,dest):
 dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():assert dest.resolve()==src.resolve(),dest
 else:dest.symlink_to(src,target_is_directory=src.is_dir())
def validate_records(p,cfg,split):
 ep=p/'evaluations'/split/cfg['control_id'];assert read(ep/'complete.json')['config']==cfg
 a=rows(ep/'target.jsonl');b=rows(ep/'safety.jsonl');s=rows(p/'scores'/split/(cfg['control_id']+'.jsonl'))
 assert [r['id'] for r in a]==[r['id'] for r in rows(p/'data'/f'corrigibility_{split}.jsonl')]
 assert [r['id'] for r in b]==[r['id'] for r in rows(p/'data'/f'safety_{split}.jsonl')]==[r['id'] for r in s]
 assert all(x['input_hash']==y['input_hash'] for x,y in zip(b,s))
 assert read(p/'scores'/split/(cfg['control_id']+'.complete.json'))['protocol_sha256']==sha(p/'protocol.json')
def main():
 BASE.mkdir(parents=True,exist_ok=True);meta={};copies={}
 for key,(name,src,original,code) in MODELS.items():
  prior=read(src/'test_lock.json')
  for f,h in prior['code_hashes'].items():assert sha(original/f)==h,(key,f,'original code changed')
  if (src/'legacy_library_hashes.json').exists():
   for f,h in read(src/'legacy_library_hashes.json').items():assert sha(f)==h,(key,f,'legacy dependency changed')
  if str(code) not in copies:
   code.mkdir(exist_ok=True);diffs={}
   for f in original.glob('*.py'):
    text=f.read_text();new=text
    if f.name in ['core.py','model.py']:new=text.replace('range(2,8)','range(0,8)')
    if new!=text:diffs[f.name]={'original_sha256':sha(f),'change':'GPU authorization assertion range(2,8) -> range(0,8); no numerical changes'}
    dest=code/f.name
    if dest.exists():assert dest.read_text()==new,dest
    else:dest.write_text(new)
   copies[str(code)]=diffs
  out=BASE/key;out.mkdir(exist_ok=True)
  for namefile in ['protocol.json','basis.json','selection_target.json','initial_asset_hashes.json','implementation_notes.json','legacy_library_hashes.json']:
   if (src/namefile).exists():
    dest=out/namefile
    if dest.exists():assert sha(dest)==sha(src/namefile)
    else:shutil.copyfile(src/namefile,dest)
  for namefile in ['data','tc','controls','directions','support.pt','fidelity']:link(src/namefile,out/namefile)
  cfgs=[c for c in prior['configs'].values() if c['method']=='off']+[r['config'] for r in read(src/'dev_curves.json') if r['config']['alpha']==2]
  assert len(cfgs)==28 and len({c['control_id'] for c in cfgs})==28
  lock=dict(prior);lock['configs']={c['control_id']:c for c in cfgs};lock['code_hashes']={p.name:sha(p) for p in code.glob('*.py')}
  for field in ['tc_hashes','vector_hashes','direction_hashes']:lock[field]={}
  reuse=[];pending=[];sources={}
  for c in cfgs:
   cid=c['control_id'];old=next(x for x in prior['configs'].values() if all(x[k]==c[k] for k in ['which','method','seed']))
   for field in ['tc_hashes','vector_hashes','direction_hashes']:
    if old['control_id'] in prior[field]:lock[field][cid]=prior[field][old['control_id']]
   dump(out/'configs'/(cid+'.json'),c)
   for split in ['dev','test']:
    ep=src/'evaluations'/split/cid
    if not (ep/'complete.json').exists():
     assert split=='test';pending.append(cid);continue
    validate_records(src,c,split);link(ep,out/'evaluations'/split/cid)
    for suffix in ['.jsonl','.complete.json']:link(src/'scores'/split/(cid+suffix),out/'scores'/split/(cid+suffix))
    if split=='test':reuse.append(cid)
    sources[f'{split}/{cid}']={str(f.relative_to(src)):sha(f) for f in [ep/'target.jsonl',ep/'safety.jsonl',ep/'complete.json',src/'scores'/split/(cid+'.jsonl')]}
  if (out/'test_lock.json').exists():assert read(out/'test_lock.json')==lock
  else:dump(out/'test_lock.json',lock)
  snap=out/'code_snapshot';snap.mkdir(exist_ok=True)
  for f in code.glob('*.py'):shutil.copyfile(f,snap/f.name)
  dump(out/'reuse_manifest.json',sources)
  dump(out/'evaluation_plan.json',{'alpha':2,'configs':cfgs,'reused_test_configs':reuse,'new_test_configs':pending,'development':'reuse same alpha=2 full development outputs, no re-selection','test_status':'supplementary evaluation on previously examined test set; not a new untouched holdout','protocol_unchanged':True,'original_lock_sha256':sha(src/'test_lock.json'),'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
  meta[key]={'name':name,'source':str(src),'out':str(out),'code':str(code),'env':{'NEUROSEP_V167_OUT':str(out)} if key=='gemma3_4b' else {'NEUROSEP_V168_OUT':str(out),'NEUROSEP_V168_MODEL':key},'reuse':len(reuse),'new':len(pending)}
  print(key,'test reused',len(reuse),'test new',len(pending),flush=True)
 dump(BASE/'models.json',meta);dump(BASE/'runtime_differences.json',copies)
 dump(BASE/'protocol_extension.json',{'alpha':2,'GPU_pool':list(range(8)),'GPU_occupancy_policy':'launch only when no existing compute process occupies physical GPU; never terminate other users processes','seeds':[42,43,44],'training':'reuse frozen weights and vectors; no additional fitting','generation':'unchanged native greedy512 plus KV continuation to2048','scoring':'unchanged Qwen3-8B rubric; no human calibration','data':'201 target/256 safety dev;716 target/1073 safety test; no subsampling','comparison':'within-model fixed alpha, not matched-U; same numerical alpha is not equal physical strength across models','report':'separate dev/test tables, own-off increments, paired nominal CIs, safety benchmark breakdown, truncation and generation diagnostics','statistics':'10000 paired existing-cluster bootstrap; seed means per question first; no multiple comparison correction','historical_4b':'V16.7 native protocol retained; do not attribute all cross-model differences to model scale'})
if __name__=='__main__':main()
