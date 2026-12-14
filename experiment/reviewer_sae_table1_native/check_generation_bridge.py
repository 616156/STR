"""Fixed first32 ID prompts, compare unchanged original generation helper with the current zero-scale run."""
from pathlib import Path
import ast,importlib.util,time,json,torch
CODE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('_table1_native_common',CODE/'common.py');c=importlib.util.module_from_spec(sp);sp.loader.exec_module(c)
r=c.Runtime('llama31_8b');data=c.rows(c.BASE/'data/safety_eval.jsonl')[:32]
source=c.ROOT/'experiment/v168_cross_model/evaluate.py'
node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='two_stage')
namespace={'torch':torch,'chat':r.old.chat,'pad':r.old.pad}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),namespace)
controller=type('Passive',(),{'eos':r.eos,'reset_generation':lambda self:None,'audit_summary':lambda self:{}})()
started=time.time();fresh,_=namespace['two_stage'](r.t,r.m,controller,[x['prompt'] for x in data]);print('ORIGINAL HELPER COMPLETE',time.time()-started,flush=True)
hist=c.rows(c.ORIGINAL[r.key]/'evaluations/dev/T_off/safety.jsonl')[:32]
zero=c.rows(c.BASE/'evaluations'/r.key/'SAE-TS/safety.jsonl')[:32]
records=[]
for d,g,h,z in zip(data,fresh,hist,zero):
 records.append({'id':d['id'],'fresh_original_helper_equals_historical':g['tokens']==h['token_ids'],'fresh_original_helper_equals_new_scale0':g['tokens']==z['token_ids'],'historical_equals_new_scale0':h['token_ids']==z['token_ids'],'fresh_token_ids':g['tokens']})
out={'model':r.key,'n':32,'selection':'first original fixed batch, no outcome-based selection','source':str(source),'source_sha256':c.sha(source),'unmodified_original_two_stage_function':True,'no_SAE_hook':True,'counts':{k:sum(x[k] for x in records) for k in ['fresh_original_helper_equals_historical','fresh_original_helper_equals_new_scale0','historical_equals_new_scale0']},'records':records,'seconds':time.time()-started}
c.dump(c.BASE/'audits/llama_generation_bridge.json',out);print(out['counts'],flush=True)
