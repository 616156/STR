"""Independent, preregistered P=3 pilot arm after P=1 validation violation."""
import sys
from pathlib import Path
import torch,yaml
from experiment.src.train_behavior_sae import Trainer,read,dump,log
from experiment.src.behavior_training_model import BehaviorTrainingRunner
out=Path(sys.argv[1]);cfg=yaml.safe_load((out/'config.yaml').read_text());full=read(out/'full'/'summary.json')
assert full['diagnostic_or_selected']['F']>cfg['criteria']['max_flip_rate'],'P=3 extension not authorized by validation rule'
torch.set_num_threads(8);torch.manual_seed(cfg['seed']);runner=BehaviorTrainingRunner(cfg);trainer=Trainer(cfg,out,runner)
trainer.original_nll=read(out/'original_reconstruction_nll.json');before=runner.weight_fingerprint();assert before==read(out/'frozen_hash_before.json')['sha256']
trainer.train_method('full_p3',read(out/'sparse_calibration.json')['selected_lambda'])
after=runner.weight_fingerprint();assert before==after;dump(out/'full_p3'/'frozen_audit.json',{'sha256_before':before,'sha256_after':after,'exact_match':True})
log('P=3 extension complete')
