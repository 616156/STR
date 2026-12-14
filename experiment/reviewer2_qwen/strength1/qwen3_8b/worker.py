
"""Evaluation/judging wrapper around the exact frozen alpha2 implementation."""
from pathlib import Path
import os,sys,json,hashlib,argparse
ROOT=Path('/home/hnyu/NeuroSep')
KEY='qwen3_8b';OUT=ROOT/'experiment/outputs/reviewer2_qwen_strength1_20261111'/KEY
SOURCE=ROOT/'experiment/outputs/reviewer2_qwen_20261110'/KEY
SOURCE_CODE=ROOT/'experiment/reviewer2_qwen/models'/KEY
CODE=Path(__file__).resolve().parent
os.environ['NEUROSEP_QWEN_OUT']=str(OUT)
sys.path.insert(0,str(SOURCE_CODE))
import evaluate as inherited_evaluate
import score as inherited_score
from core import read,dump,sha,torch,binding,direction_path
from controls import vector_name
def verify():
 lock=read(OUT/'extension_lock.json')
 for name,digest in lock['wrapper_code_hashes'].items():assert sha(CODE/name)==digest,('wrapper changed',name)
 for name,digest in lock['source_code_hashes'].items():assert sha(SOURCE_CODE/name)==digest,('source code changed',name)
 assert sha(SOURCE/'test_lock.json')==lock['source_test_lock_sha256']
 assert sha(OUT/'test_lock.json')==lock['extension_test_lock_sha256']
 assert sha(OUT/'source_assets.json')==lock['source_assets_sha256']
 assert sha(OUT/'baseline_references.json')==lock['baseline_references_sha256']
 assert sha(OUT/'alpha2_references.json')==lock['alpha2_references_sha256']
 assert sha(OUT/'source_asset_verification.json')==lock['source_asset_verification_sha256']
 assert sha(OUT.parent/'shared/protocol.json')==lock['extension_shared_protocol_sha256']
def tensor_sha(x):return hashlib.sha256(x.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
original_install=inherited_evaluate.install
def audited_install(cfg):
 assert cfg['alpha'] in [1] and cfg['method'] in ['CAA','SSV','OPIUM']
 assert cfg==read(OUT/'test_lock.json')['configs'][cfg['control_id']]
 t,m,pair,c=original_install(cfg)
 b=float(binding()['b'])
 if cfg['method']=='CAA':
  p=direction_path(cfg['which'],cfg['seed']);raw=torch.load(p,weights_only=True)['CAA'].cuda()
  unit=inherited_evaluate.project(c,raw,b).detach()
 else:
  p=OUT/'controls'/vector_name(cfg['which'],cfg['seed'],cfg['method'])/'vector.pt'
  unit=torch.load(p,weights_only=True)['vector'].cuda()
 expected=unit*cfg['alpha'];equal=torch.equal(c.vector,expected)
 base_norm=float(c.norm(unit).detach());applied_norm=float(c.norm(c.vector).detach());requested=cfg['alpha']*b
 assert equal and torch.isfinite(c.vector).all()
 assert tensor_sha(unit)==tensor_sha(c.vector),'alpha1 must preserve the exact unit-alpha tensor'
 assert abs(base_norm-b)<max(1e-5,b*1e-5)
 assert abs(applied_norm-requested)<max(1e-4,requested*1e-5),(applied_norm,requested)
 source=read(OUT/'source_assets.json')['configs'][cfg['control_id']]
 record={'passed':True,'config':cfg,'actual_alpha':cfg['alpha'],'source_control_id':source['source_control_id'],'source_payload_path':str(p.resolve()),'source_payload_sha256':sha(p),'source_tc_sha256':source['source_tc_sha256'],'unit_alpha_tensor_sha256':tensor_sha(unit),'applied_tensor_sha256':tensor_sha(c.vector),'applied_equals_unit_times_requested_alpha':equal,'unit_alpha_nominal_norm':base_norm,'applied_nominal_norm':applied_norm,'expected_nominal_norm':requested,'radius_b':b,'alpha_from_nominal_norm_ratio':applied_norm/base_norm,'space':c.space,'operation':c.operation,'steering_mask':'all valid tokens, inherited unchanged','norm_semantics':'Nominal physical/decoded control vector before ReLU clipping; realized post-clipping and BF16 perturbations need not equal this norm.','no_projection_after_alpha':True,'source_runtime_unchanged':True}
 dump(OUT/'evaluations/test'/cfg['control_id']/'actual_control.json',record)
 return t,m,pair,c
def main():
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['evaluate','score']);ap.add_argument('--config',type=Path);ap.add_argument('--manifest',type=Path);a=ap.parse_args();verify()
 if a.mode=='evaluate':
  inherited_evaluate.install=audited_install
  inherited_evaluate.run(read(a.config),'test')
 else:
  pack=read(a.manifest);assert pack['split']=='test'
  for c in pack['configs']:assert c==read(OUT/'test_lock.json')['configs'][c['control_id']]
  inherited_score.run(pack['configs'],'test')
if __name__=='__main__':main()
