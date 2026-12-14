"""Use the unchanged original-project Qwen judge for new revision generations."""
from pathlib import Path
import os,sys,argparse,json,hashlib
ROOT=Path('/home/hnyu/NeuroSep');OUT=ROOT/'experiment/outputs/reviewer2_qwen_rimsky_revision_20261111/qwen3_14b';CODE=ROOT/'experiment/reviewer2_qwen/models/qwen3_14b'
os.environ['NEUROSEP_QWEN_OUT']=str(OUT);sys.path.insert(0,str(CODE))
from score import run
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);a=p.parse_args();pack=json.loads(Path(a.manifest).read_text());lock=json.loads((OUT/'newrun_lock.json').read_text());assert pack['split']=='test'
 for c in pack['configs']:assert c==lock['configs'][c['control_id']]
 run(pack['configs'],'test')
