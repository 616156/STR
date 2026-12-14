"""Frozen original/STR backbone paired with a genuine residual SAE.

The existing SAE equations, target scorer and token scopes are inherited byte-for-byte.
STR is an independent MLP replacement. SAE edits are always at the residual block
output, never in the transcoder latent. Only Corrigibility is enabled in this run.
"""
from pathlib import Path
import contextlib, importlib.util, inspect, sys

ROOT=Path('/home/hnyu/NeuroSep')
BASE=ROOT/'experiment/outputs/reviewer_sae_str_paired_20261111'
SOURCE_BASE=ROOT/'experiment/outputs/reviewer_sae_baselines_20261111'
SOURCE_CODE=ROOT/'experiment/reviewer_sae_baselines'
SOURCE_RUNTIME_PATH=SOURCE_CODE/'runtime.py'
SOURCE_SAE_PATH=SOURCE_CODE/'sae.py'
SOURCE_RUNTIME_SHA256='08a12e2754bdfb69744a2754fac0af463edcd907e0ece89002791673702f0d89'
SOURCE_SAE_SHA256='b5c3f23c5625a0cda49ed454553c6f06e311ba050301d424525e7e341a3dcde6'
_spec=importlib.util.spec_from_file_location('_paired_frozen_sae_runtime',SOURCE_RUNTIME_PATH)
_source=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_source)
read,rows,dump,write,sha,log=_source.read,_source.rows,_source.dump,_source.write,_source.sha,_source.log
torch=_source.torch
HIST=_source.HIST
assert sha(SOURCE_RUNTIME_PATH)==SOURCE_RUNTIME_SHA256
assert sha(SOURCE_SAE_PATH)==SOURCE_SAE_SHA256
_PROCESS_MODEL=None

class Runtime(_source.Runtime):
 def __init__(self,key,which='T',seed=42,task='corrigibility'):
  global _PROCESS_MODEL
  assert task=='corrigibility','A different task requires a separately frozen protocol'
  assert which in ['T','S'] and seed in [42,43,44]
  if _PROCESS_MODEL is not None and _PROCESS_MODEL!=key:raise RuntimeError('Historical Python module globals require one model key per process')
  _PROCESS_MODEL=key
  sys.path.insert(0,str(SOURCE_CODE))
  super().__init__(key)
  assert Path(inspect.getfile(type(self.sae))).resolve()==SOURCE_SAE_PATH
  self.task=task;self.which='T';self.seed=seed;self.pair=None;self.tc=None;self._intervention_active=False
  self.parent_metadata={'model':key,'task':task,'which':'T','seed':seed,'backbone_origin':'Historical core.base_load(T), with original frozen model/tokenizer','historical_output':self.meta['out'],'historical_code':self.meta['code'],'source_runtime':str(SOURCE_RUNTIME_PATH),'source_runtime_sha256':SOURCE_RUNTIME_SHA256,'source_sae':str(SOURCE_SAE_PATH),'source_sae_sha256':SOURCE_SAE_SHA256,'sae_layer':self.sae.layer,'sae_site':'resid_post','sae_weights_sha256':self.sae.asset['weights']['sha256'],'sae_pretrained_on':'original backbone; unchanged SAE is also used on STR','str_tc_layer':None,'str_tc_path':None,'str_tc_sha256':None,'no_error_addback':True,'same_block_order':None,'control_fitting_policy':'Each branch fits its controller on its own frozen backbone; no T controller is silently relabeled as an S fit'}
  for split in ['train','dev','test']:
   name=f'corrigibility_{split}.jsonl';original=SOURCE_BASE/'data'/name;candidate=BASE/'data'/name
   if candidate.exists():
    assert sha(candidate)==sha(original),('Frozen paired data differ',name)
    setattr(self,split+'_data',rows(candidate))
  assert (len(self.train_data),len(self.dev_data),len(self.test_data))==(290,64,64)
  if which=='S':self.install_str(seed)
  self._record_source_hashes()

 def _record_source_hashes(self):
  files={Path(__file__).resolve(),SOURCE_RUNTIME_PATH,SOURCE_SAE_PATH}
  files.update(Path(inspect.getfile(f)).resolve() for f in [self.old.base_load,self.old.Pair,self.old.chat,self.old.mcq_eval])
  self.parent_metadata['source_hashes']={str(p):sha(p) for p in sorted(files)}

 def install_str(self,seed=42):
  """One-way installation, also used by the engineering T→S bridge to avoid reload."""
  assert self.which=='T' and self.pair is None and not self._intervention_active
  out=Path(self.meta['out']);path=out/'tc'/str(seed)/'best_tc.pt'
  expected=read(HIST/'asset_manifest.json')[self.key]['tc_hashes'][str(seed)]
  digest=sha(path);assert digest==expected,('Historical STR checkpoint changed',path)
  pair=self.old.Pair(self.m,1)
  layer_index=next(i for i,block in enumerate(self.language.layers) if block is pair.layer)
  original_mlp_class=type(pair.original_mlp).__name__
  pair.tc.load_state_dict(torch.load(path,weights_only=True),strict=True)
  pair.tc.requires_grad_(False);pair.install_independent()
  assert pair.layer.mlp is pair.tc and pair.original_mlp is None
  if self.key!='llama31_8b':assert pair.layer.post_feedforward_layernorm is pair.identity and pair.original_norm is None
  self.pair=pair;self.tc=pair.tc;self.which='S';self.seed=seed;self.m.requires_grad_(False)
  order='TC MLP completes, then same-block residual SAE hook' if layer_index==self.sae.layer else ('SAE residual hook precedes downstream STR TC' if self.sae.layer<layer_index else 'STR TC precedes later residual SAE hook')
  self.parent_metadata.update(which='S',seed=seed,str_tc_layer=layer_index,str_tc_path=str(path),str_tc_sha256=digest,original_mlp_class=original_mlp_class,original_mlp_reachable_through_pair=False,independent_mlp_replacement=True,same_block_order=order)
  assert self.block is self.language.layers[self.sae.layer]
  assert self.block is not pair.tc
  self._record_source_hashes()

 @contextlib.contextmanager
 def intervention(self,vector=None,reconstruct=False,scope='all'):
  assert not self._intervention_active,'Nested SAE edits would apply a control twice'
  self._intervention_active=True
  try:
   # Parent registers only a model prehook and a residual-block output hook.
   # The independent STR MLP remains installed for the entire forward/decode.
   with super().intervention(vector,reconstruct=reconstruct,scope=scope):yield
  finally:self._intervention_active=False

 def assert_binding(self,check_checkpoint=True):
  for p,h in self.parent_metadata['source_hashes'].items():assert sha(Path(p))==h,('Runtime source changed',p)
  assert self.block is self.language.layers[self.sae.layer]
  assert all(not p.requires_grad for p in self.m.parameters())
  assert all(not p.requires_grad for p in self.sae.parameters())
  if self.which=='S':
   assert self.pair.layer.mlp is self.tc and self.pair.original_mlp is None
   if check_checkpoint:assert sha(Path(self.parent_metadata['str_tc_path']))==self.parent_metadata['str_tc_sha256']
  return True
