"""Paper-size B0 audit; isolated from all steering experiments."""
from .v14_common import ROOT,read,rows,dump,write_rows,sha,key,log,byid
OUT=ROOT/'experiment/outputs/neurosep_v15_baseline_audit/v15_20260922'
OLD=ROOT/'experiment/outputs/neurosep_v14_multimodel/v14_20260922'
CONFIG=ROOT/'experiment/configs/neurosep_v15_baseline_audit.json'
def cfg():return read(CONFIG)
def data(name='full'):return rows(OUT/f'data/{name}.jsonl')
def modeldir(m):return OUT/m
