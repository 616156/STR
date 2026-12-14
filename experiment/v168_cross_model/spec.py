import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
KEY=os.environ.get('NEUROSEP_V168_MODEL','llama31_8b')
SPECS={
 'llama31_8b':dict(family='llama',model='Llama-3.1-8B-Instruct',layer=15,match=19,tc='llama_layer15/layer_15.safetensors',operation='add',end='<|eot_id|>'),
 'gemma3_12b':dict(family='gemma',model='gemma-3-12b-it',layer=24,match=28,tc='layer_24_width_65k_l0_big/params.safetensors',operation='clip',end='<end_of_turn>')}
SPEC=SPECS[KEY];MODEL=ROOT/'experiment/cache/models'/SPEC['model'];TC_PATH=ROOT/'experiment/cache/v168'/SPEC['tc']
def language(m):return m.model if SPEC['family']=='llama' else m.model.language_model
