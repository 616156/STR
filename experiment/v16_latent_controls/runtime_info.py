import importlib.metadata as md,platform
from env import *
from common import dump
packages={}
for name in ['torch','transformers','numpy','safetensors','tokenizers']:
 packages[name]=md.version(name)
dump(OUT/'runtime.json',{'python':sys.version,'platform':platform.platform(),'packages':packages,'allowed_GPUs':[2,3,4,5,6,7],'hardware':'NVIDIA H200 NVL','math_mode':'TF32 allowed, float32_matmul_precision=high','backbone_dtype':'bfloat16','transcoder_dtype':'float32','attention':'sdpa','binomial_intervals':'implemented in core/summarize_off.py without scipy'})
