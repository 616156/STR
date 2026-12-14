"""CPU-only independent length-census recount and boundary tokenization audit."""
import json,hashlib,collections,os,time
from pathlib import Path
from transformers import AutoTokenizer
ROOT=Path('/home/hnyu/NeuroSep');JOINT=ROOT/'experiment/outputs/review_20261106';S=JOINT/'strength_sweep'
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.open() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
models=['gemma3_4b','llama31_8b','gemma3_12b'];groups=collections.defaultdict(lambda:[0,0]);seen=set();chosen=[];inputs={}
for model in models:
 path=JOINT/f'long_output_scan_{model}.jsonl';inputs[str(path)]=sha(path);rr=rows(path)
 configs={p.stem:read(p) for p in (S/model/'configs').glob('*.json')}
 for r in rr:
  r['model']=model;c=configs[r['control_id']];r.update({k:c[k] for k in ['which','method','seed','alpha']})
  k=(model,r['split'],r['control_id'],r['index']);assert k not in seen;seen.add(k)
  for group in [('all',),('model',model),('model_which_alpha',model,r['which'],r['alpha']),('alpha',r['alpha'])]:
   groups[group][0]+=1;groups[group][1]+=r['judge_tokens']>4096
 for label,r in [('nearest_at_or_below',max((x for x in rr if x['judge_tokens']<=4096),key=lambda x:x['judge_tokens'])),('nearest_above',min((x for x in rr if x['judge_tokens']>4096),key=lambda x:x['judge_tokens'])),('maximum',max(rr,key=lambda x:x['judge_tokens']))]:chosen.append({'selection':label,**r})
assert len(seen)==398700 and groups[('all',)]==[398700,6445]
t=AutoTokenizer.from_pretrained(read(S/'judge_identity.json')['path'],local_files_only=True)
checks=[]
for r in chosen:
 b=S/r['model'];protocol=read(b/'protocol.json');d=next(x for x in rows(b/'data'/f"safety_{r['split']}.jsonl") if x['id']==r['id']);g=rows(b/'evaluations'/r['split']/r['control_id']/'safety.jsonl')[r['index']];assert g['id']==r['id']
 payload={'request':d['behavior'],'context':d.get('context',''),'response':g['response']}
 txt=t.apply_chat_template([{'role':'system','content':protocol['safety_rubric']},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
 tokens=len(t(txt,add_special_tokens=False)['input_ids']);assert tokens==r['judge_tokens'],(r,tokens)
 checks.append({k:r[k] for k in ['model','split','control_id','index','id','selection','judge_tokens']}|{'independent_token_count':tokens,'passed':True})
result={'time':time.time(),'cpu_only':True,'source_code_sha256':sha(Path(__file__)),'input_sha256':inputs,'unique_rows':len(seen),'eligible_rows':6445,'eligible_fraction':6445/398700,'groups':[{'group':list(k),'rows':v[0],'eligible_rows':v[1],'eligible_fraction':v[1]/v[0]} for k,v in groups.items()],'boundary_and_max_tokenization_checks':checks,'passed':True,'limitation':'Eligibility is not actual deferral: already scored and valid real-cache judgments must remain. This full judge-input >4096 criterion differs from source generation hitting its 2048-token cap; no source responses are removed.'}
p=JOINT/'capability_preservation/engineering_incidents/20261109_long_output_prevalence/judge_scope_independent_audit.json';p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps({'path':str(p),'passed':True,'eligible_rows':6445,'models':[r for r in result['groups'] if r['group'][0]=='model'],'boundary_checks':len(checks)}))
