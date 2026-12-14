"""Run the unchanged frozen evaluator with a requested-alpha installation audit."""
from pathlib import Path
import os,sys,argparse
ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'experiment/outputs/reviewer2_qwen_strength34_20261111/qwen3_14b'
SOURCE=ROOT/'experiment/outputs/reviewer2_qwen_20261110/qwen3_14b'
os.environ['NEUROSEP_QWEN_OUT']=str(OUT)
sys.path.insert(0,str(ROOT/'experiment/reviewer2_qwen/models/qwen3_14b'))
import evaluate as original
from core import *
from controls import vector_name
original_install=original.install
def audited_install(cfg):
 t,m,pair,c=original_install(cfg);assert cfg['alpha'] in [3,4] and cfg['method']!='off'
 if cfg['method']=='CAA':
  source=direction_path(cfg['which'],cfg['seed']);pack=torch.load(source,weights_only=True);v=project(c,pack['CAA'].cuda(),binding()['b']).detach()
 else:
  source=OUT/'controls'/vector_name(cfg['which'],cfg['seed'],cfg['method'])/'vector.pt';v=torch.load(source,weights_only=True)['vector'].cuda()
 expected=v*cfg['alpha'];assert torch.isfinite(c.vector).all() and torch.equal(c.vector,expected)
 radius=float(binding()['b']);actual=float(c.norm(c.vector));unscaled=float(c.norm(v));assert abs(actual-cfg['alpha']*radius)/(cfg['alpha']*radius)<.002
 lock=read(OUT/'test_lock.json');expected_hash=lock['direction_hashes' if cfg['method']=='CAA' else 'vector_hashes'][cfg['control_id']];assert sha(source)==expected_hash
 dump(OUT/'evaluations/test'/cfg['control_id']/'actual_control.json',{'config':cfg,'requested_alpha':cfg['alpha'],'actual_applied_alpha':cfg['alpha'],'vector_equals_frozen_unit_alpha_vector_times_requested_alpha':True,'finite_vector':True,'normalization_radius_b':radius,'unit_alpha_nominal_physical_norm':unscaled,'scaled_nominal_physical_norm':actual,'expected_nominal_physical_norm':cfg['alpha']*radius,'clip_realized_norm_not_constrained_to_nominal':True,'source_asset_path':str(source.resolve()),'source_asset_sha256':expected_hash,'source_alpha2_control_id':lock['source_control_ids'][cfg['control_id']],'source_tc_sha256':lock['tc_hashes'][cfg['control_id']],'weights_refitted_this_run':False,'all_valid_token_mask':True,'source_runtime_unchanged':True})
 return t,m,pair,c
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--split',default='test',choices=['test']);a=p.parse_args();original.install=audited_install;original.run(read(a.config),a.split)
