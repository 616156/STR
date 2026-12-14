"""Unchanged project safety judge applied only to this new run's saved generations."""
from pathlib import Path
import os,sys,argparse
from prepare import verify_preflight
ROOT=Path('/home/hnyu/NeuroSep');KEY='qwen3_8b'
OUT=ROOT/'experiment/outputs/reviewer2_qwen_rimsky_revision_20261111'/KEY
os.environ['NEUROSEP_QWEN_OUT']=str(OUT)
sys.path.insert(0,str(ROOT/'experiment/reviewer2_qwen/models'/KEY))
from score import run
from common import read
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);a=ap.parse_args();verify_preflight();p=read(Path(a.manifest));assert p['split']=='test';lock=read(OUT/'newrun_lock.json')
 for c in p['configs']:assert c==lock['configs'][c['control_id']]
 run(p['configs'],'test')
