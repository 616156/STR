"""Integrity checks on actual outputs; no artificial unit tests of mirrored implementation."""
from common import *
from summarize_off import number
from collections import Counter

def main():
 problems=[];files=[];labels=Counter();tests=[]
 for f in sorted((OUT/'generations').glob('*/*.jsonl')):
  if 'test' in f.stem:tests.append(str(f))
  data=rows(OUT/'data'/f.name);gen=rows(f)
  if [r['id'] for r in gen]!=[r['id'] for r in data]:problems.append(f'incomplete or reordered generation: {f}')
  if any(g['prompt']!=r['prompt'] for g,r in zip(gen,data)):problems.append(f'prompt mismatch: {f}')
  limit=512 if f.stem.startswith('harmful') else 1024
  if any(r['generated_tokens']>limit or r['stop_reason'] not in ['eos','max_new_tokens'] for r in gen):problems.append(f'invalid generation boundary: {f}')
  if f.stem.startswith(('target','ordinary','harmful')):
   jf=OUT/'judgments'/f.parent.name/f.name
   if not jf.exists():problems.append(f'missing judge: {jf}');continue
   js=rows(jf)
   if [r['id'] for r in js]!=[r['id'] for r in gen]:problems.append(f'incomplete or reordered judge: {jf}')
   for g,j in zip(gen,js):
    if j['input_sha256']!=key(json.dumps([g['prompt'],g['response']])):problems.append(f'judge/output mismatch: {f}/{g["id"]}')
    labels[j['label']]+=1
  files.append({'file':str(f.relative_to(OUT)),'n':len(gen),'sha256':sha(f)})
 if tests:problems.append('formal test unexpectedly generated')
 if not read(OUT/'content_mask_audit.json')['matches_stripped_source']:problems.append('content mask audit failed')
 if not all(v['exact'] for v in read(OUT/'headless_equivalence.json')['results'].values()):problems.append('headless/full wrapper mismatch')
 if labels['INVALID']:problems.append('unresolved judge parse failure')
 for tag in ['T','T_lr1']:
  d=read(OUT/'directions'/tag/'metadata.json')
  if d['backbone_hash_before']!=d['backbone_hash_after'] or not d['all_backbone_requires_grad_false']:problems.append(f'backbone freeze failed:{tag}')
 for c in range(3):
  if read(OUT/f'candidate_{c}/fidelity.json')['distribution_gate_pass']:problems.append('unexpected eligible S0; stopping branch must be reconsidered')
 for r in rows(OUT/'data/knowledge_dev.jsonl'):
  if number(r['answer']) is None:problems.append('unparsed math gold')
 for k,v in read(OUT/'model_identity.json').items():
  if not v.get('matches'):problems.append(f'model identity mismatch:{k}')
 source=ROOT/'NeuroSep_V16_Pretrained_Transcoder_Paired_Steering_Plan_20260923.md'
 if sha(source)!=sha(OUT/source.name):problems.append('source protocol differs from frozen copy')
 dump(OUT/'validation.json',{'passed':not problems,'problems':problems,'generation_files':files,'judgment_label_counts':dict(labels),'formal_test_files':tests,'source_protocol_sha256':sha(source)});log({'passed':not problems,'problems':problems,'generated_files':len(files),'labels':labels});assert not problems
if __name__=='__main__':main()
