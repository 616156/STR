"""Run the frozen evaluator with independently validated clean-prefix SSV KV.

Target scoring, data, greedy decoding and two-stage batching remain frozen.
The additional execution protocol binds the optimization and per-model checks.
"""
from pathlib import Path
import importlib.util,json,sys
CODE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('_table1_reference_evaluator',CODE/'evaluate.py');ref=importlib.util.module_from_spec(sp);sp.loader.exec_module(ref)
c=ref.c
extension_path=c.BASE/'cached_execution_protocol.json'
ext=c.read(extension_path)
assert ext['frozen'] and ext['reference_protocol_sha256']==c.sha(c.BASE/'protocol.json')
for path,h in ext['source_hashes'].items():assert c.sha(path)==h,('Changed cache extension source',path)
from native_ssv_cached import NativeSSVCached
cached=None
old_frozen=ref.frozen
old_dump=c.dump
old_generate=ref.two_stage

def frozen(path,cfg):
 if path.name=='config.json':
  assert cfg['method']=='SAE-SSV'
  checked=ext['models'][cfg['model']]
  assert checked['passed'] and checked['control_sha256']==cfg['control_sha256']
  cfg['generation_backend']={'name':'clean_prefix_full_dynamic_kv','extension_protocol_sha256':c.sha(extension_path),'validation':checked,
    'semantics':'current-last-token SAE edit; steered token KV cropped, token recomputed without SAE before committing prefix; native sliding attention mask retained',
    'two_stage':'512 then select unfinished rows and continue to2048','numeric_scope':'greedy/logit equivalence checked on fixed short/long and staged fixtures; finite precision identity is not asserted on untested prompts'}
  cfg['strength']['use_cache']=True
  cfg['strength']['prefix_recomputed_every_prediction']=False
  cfg['strength']['cache_policy']='Only unsteered prefix KV retained; steered current token rolled back before clean commit'
 old_frozen(path,cfg)

def two_stage(runtime,prompts,native=None):
 global cached
 assert native is not None
 if cached is None:cached=NativeSSVCached(runtime,native.coeff,native.indices,native.scale)
 assert cached.r is runtime
 return cached.generate_two_stage(prompts,first=512,total=2048)

def dump(path,value):
 if path.name=='complete.json' and 'config' in value and value['config'].get('method')=='SAE-SSV':
  value['generation_backend']=value['config']['generation_backend']
  value['optimized_generation_metadata']=cached.metadata() if cached else None
  for source,h in ext['source_hashes'].items():assert c.sha(source)==h
 old_dump(path,value)
ref.frozen=frozen;ref.two_stage=two_stage;c.dump=dump
if __name__=='__main__':ref.main()
