import sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiment/outputs/v16_latent_controls/v165_20260923'
os.environ['NEUROSEP_V163_RUN']=str(OUT)
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
