"""Rebuild the V14 report and figures after all frozen tests and judges finish."""
import subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiment.src.v14_common import *
for module in ['v14_integrity','v14_report','v14_plot']:
 subprocess.run([sys.executable,'-m','experiment.src.'+module],cwd=ROOT,check=True)
assert (ROOT/'result_exp_V14_multimodel.md').read_bytes()==(OUT/'report.md').read_bytes()
assert read(OUT/'integrity.json')['status']=='PASS'
files=list((ROOT/'experiment/src').glob('*.py'))+list((ROOT/'experiment/scripts').glob('*v14*.py'))+[CONFIG,ROOT/'experiment/configs/v14_plot_requirements.txt']
dump(OUT/'audit/final_source_manifest.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(files) if p.exists()})
artifacts=['summary.json','report.md','results.csv','dev_candidates.csv','tradeoff.png','dev_tradeoff.png','integrity.json']
dump(OUT/'COMPLETE.json',{'status':'COMPLETE','summary_sha':sha(OUT/'summary.json'),'report_sha':sha(OUT/'report.md'),'artifacts':{p:sha(OUT/p) for p in artifacts},'source_manifest_sha':sha(OUT/'audit/final_source_manifest.json')})
log('V14 COMPLETE: all 24 configurations, judgments, integrity checks, report and plots')
