from common import *
import subprocess
base=Path(__file__).parent
for stage in ['semantic_candidates.py','prepare_pair_cache.py','prepare_pair_cache.py --confirm','run_confirm_pairs.py','summarize_audit.py','protection_pairs.py','prepare_protection_reviews.py pairs','run_protection_stage.py pairs --judge llama','finalize_protection.py']:
 parts=stage.split();log(stage)
 with (OUT/'logs'/'cumulative_audit_replay.log').open('a') as f:subprocess.run([PYTHON,str(base/parts[0])]+parts[1:],stdout=f,stderr=subprocess.STDOUT,check=True)
log('cumulative audit complete')
