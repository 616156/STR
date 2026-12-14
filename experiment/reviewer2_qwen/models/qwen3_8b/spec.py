"""Frozen Qwen3-8B assets; a priori midpoint, no test-set layer selection."""
from pathlib import Path
ROOT=Path('/home/hnyu/NeuroSep')
KEY='qwen3_8b'
MODEL=Path('/home/hnyu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218')
TC_PATH=Path('/home/hnyu/.cache/huggingface/hub/models--mwhanna--qwen3-8b-transcoders/snapshots/dc677109cde096a85d03fff4f73a3ec88e7e2105/layer_17.safetensors')
SOURCE_DIR=ROOT/'experiment/outputs/reviewer2_qwen_20261110/qwen3_8b/sources'
SPEC=dict(family='qwen',model='Qwen/Qwen3-8B',layer=17,match=21,operation='clip',end='<|im_end|>',
 model_revision=MODEL.name,tc_repo='mwhanna/qwen3-8b-transcoders',tc_revision=TC_PATH.parent.name,
 activation='relu',before_ln=False,x_scale=1.,y_scale=1.,skip_connection=False,
 TC_compute_dtype='bfloat16',TC_optimization_master_dtype='float32',thinking=False,
 layer_policy='a priori midpoint, last layer in first half of36, zero based')
def language(m):return m.model
