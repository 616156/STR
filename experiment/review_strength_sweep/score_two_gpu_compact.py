"""Two-GPU whole-layer judge plus inference-only pointwise temporary reuse."""
import os
os.environ['PYTORCH_ALLOC_CONF']='expandable_segments:True'
from judge_compact_mlp import install
install()
from score_two_gpu import main
if __name__=='__main__':main()
