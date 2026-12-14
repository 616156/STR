import sys,tempfile,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import workflow as w
from evaluate import config
with tempfile.TemporaryDirectory(prefix='v168_score_manifest_') as temp:
 w.OUT=Path(temp);calls=[];w.jobs_run=lambda jobs,gpus:calls.append(jobs)
 first=[config('T','CAA',42,.25)];extra=[config('S','CAA',42,.333333)]
 w.evaluate_many(first,'dev',(2,3));old_jobs=calls[-1];old_paths=[Path(j['argv'][-1]) for j in old_jobs];old_contents=[p.read_text() for p in old_paths]
 w.evaluate_many(extra,'dev',(2,3));new_jobs=calls[-1]
 assert not ({j['id'] for j in old_jobs}&{j['id'] for j in new_jobs})
 assert [p.read_text() for p in old_paths]==old_contents
 assert json.loads(Path(new_jobs[0]['argv'][-1]).read_text())['configs']==extra
 w.evaluate_many(first,'dev',(2,3,4));resharded=calls[-1];assert not ({j['id'] for j in old_jobs}&{j['id'] for j in resharded});assert [p.read_text() for p in old_paths]==old_contents
print('PASS: calibration scoring has separate job IDs/manifests; earlier scoring inputs preserved.')
