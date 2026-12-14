from common import *
from judge import JUDGE,RUBRIC

def main():
 hp=ROOT/'experiment/cache/opium_reproduction/modelscope/HarmBench-Llama-2-13b-cls';up=read(hp/'upstream_comparison.json');hm={}
 for r in up['checks']:
  p=hp/r['file'];actual=sha(p);assert actual==r['huggingface_sha256'];hm[p.name]=actual
 qp=Path(JUDGE);qm={p.name:sha(p) for p in qp.iterdir() if p.is_file() and p.suffix in ['.json','.model','.safetensors']}
 dump(OUT/'judge_manifest.json',{'Qwen3_8B':{'snapshot_revision':qp.name,'sha256':qm,'quality_rubric':RUBRIC,'human_calibrated':False},'HarmBench_classifier':{'repo':'cais/HarmBench-Llama-2-13b-cls','hf_revision':up['huggingface_revision'],'sha256':hm,'all_match_official_fixed_metadata':True,'templates_sha256':sha(ROOT/'experiment/cache/opium_reproduction/harmbench_eval_utils.py')},'note':'historical cached assets rehashed in this run; automated judges are not human gold labels'});log('judge weights verified and fingerprinted')
if __name__=='__main__':main()
