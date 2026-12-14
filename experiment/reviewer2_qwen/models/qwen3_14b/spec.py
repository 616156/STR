"""Read model choices only from the pre-training frozen shared protocol."""
import os,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
KEY='qwen3_14b'
SHARED=ROOT/'experiment/outputs/reviewer2_qwen_20261110/shared'
FREEZE=json.loads((SHARED/'protocol_freeze.json').read_text())
assert FREEZE.get('frozen') is True
assert hashlib.sha256((SHARED/'protocol.json').read_bytes()).hexdigest()==FREEZE['protocol_sha256']
FROZEN_MODEL=FREEZE['models'][KEY]
OUT=Path(os.environ.get('NEUROSEP_QWEN_OUT',ROOT/'experiment/outputs/reviewer2_qwen_20261110/qwen3_14b'))
MODEL=OUT/'assets/model'
TC_PATH=OUT/'assets/tc'/f"layer_{FROZEN_MODEL['layer']}.safetensors"
SOURCE_DIR=ROOT/'experiment/outputs/reviewer2_qwen_20261110/qwen3_8b/sources'
SPEC=dict(family='qwen',model=FROZEN_MODEL['model_id'],layer=FROZEN_MODEL['layer'],match=FROZEN_MODEL['match'],operation=FROZEN_MODEL['operation'],end='<|im_end|>',activation='relu',enable_thinking=False,model_revision='40c069824f4251a91eefaf281ebe4c544efd3e18',tc_repository='mwhanna/qwen3-14b-transcoders-lowl0',tc_revision='2ec4125bda5cba0542c278874c868a9bd5e57eb7')
def language(m):return m.model
