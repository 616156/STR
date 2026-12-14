"""Single-device full64 comparator for layer-placement bridge; no production writes."""
import os,sys,runpy
os.environ['PYTORCH_ALLOC_CONF']='expandable_segments:True'
from pathlib import Path
from score_resources import install
install();sys.argv=[str(Path(__file__).with_name('judge_pair_probe.py')),*sys.argv[1:]];runpy.run_path(sys.argv[0],run_name='__main__')
