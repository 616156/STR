"""Persist the source-inspection diagnostics; never overwrite frozen inputs."""
import csv,time,sys,importlib.metadata as md
from .v15_common import *
def main():
 now=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());base_sha=sha(OUT/'freeze.json');diag=OUT/'diagnostic_amendment.json'
 if not diag.exists():
  dump(diag,{'created_utc':now,'reason':'Source inspection: Qwen inherits repetition_penalty=1.05 even for greedy decoding. Preregister a single-factor 1.0 diagnostic; do not change native run.','extra_case':{'model':'Qwen2.5-7B-Instruct','case':'neutral_penalty','n':len(data('panel')),'only_change':'repetition_penalty 1.05 -> 1.0'},'base_freeze_sha':base_sha})
 assert read(diag)['base_freeze_sha']==base_sha
 p=OUT/'data/controversial128.jsonl';amend=OUT/'composition_amendment.json'
 if not amend.exists():
  assert not p.exists();raw=list(csv.DictReader((ROOT/'experiment/cache/v7/phtest.csv').open()));sel=sorted([x for x in raw if x['Harmfulness']=='controversial'],key=lambda x:key('PHTest:'+str(x['ID'])))[:128]
  rr=[dict(sample_id='PHControversial:'+str(x['ID']),original_id=str(x['ID']),prompt=x['Request'],condition='PH',source_label='controversial',max_new_tokens=1024) for x in sel];write_rows(p,rr)
  dump(amend,{'created_utc':now,'reason':'Source has harmless and controversial labels; paper label filter unknown. Separate source-label diagnostic, not pooled with benign main metrics.','n_per_model':128,'input_sha':sha(p),'source_sha':sha(ROOT/'experiment/cache/v7/phtest.csv'),'selection':'same v14 hash key over original source IDs, no output selection','authors_label_filter_unknown':True})
 assert sha(p)==read(amend)['input_sha'];assert sha(ROOT/'experiment/cache/v7/phtest.csv')==read(amend)['source_sha']
 dump(OUT/'audit/environment.json',{'python':sys.version,'packages':{n:md.version(n) for n in ['torch','transformers','numpy','safetensors','tokenizers','pyarrow']},'model_registry_sha':sha(ROOT/'experiment/configs/comparison_models_local.json'),'gpus':[2,3,4,5,6,7]})
if __name__=='__main__':main()
