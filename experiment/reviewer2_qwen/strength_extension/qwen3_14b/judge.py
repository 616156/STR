"""Run the unchanged source safety judge with isolated output paths."""
from pathlib import Path
import os,sys,argparse
ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'experiment/outputs/reviewer2_qwen_strength34_20261111/qwen3_14b'
os.environ['NEUROSEP_QWEN_OUT']=str(OUT)
sys.path.insert(0,str(ROOT/'experiment/reviewer2_qwen/models/qwen3_14b'))
from score import run
from common import read
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);a=p.parse_args();r=read(a.manifest);run(r['configs'],r['split'])
