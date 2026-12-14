"""CPU-only completion waiter; never launches inference or reports partial results complete."""
from common import *
import subprocess,sys,time,traceback


def main():
    run=DEFAULT_RUN;destination=run/'workers/final_analysis';destination.mkdir(parents=True,exist_ok=True)
    dump(destination/'pid.json',dict(pid=os.getpid(),started_at=time.time(),code_sha256=sha(__file__)))
    last=None
    try:
        while True:
            target=list(run.glob('target_evaluations/*/*/test/*/complete.json'))
            generations=list(run.glob('safety_generations/*/*/*/complete.json'))
            judged=list(run.glob('safety_judgments/*/official.complete.json'))
            unknown=sum(read(p).get('unknown',0) for p in judged)
            current=(len(target),len(generations),len(judged),unknown)
            state=dict(status='waiting',target_complete=current[0],generation_complete=current[1],judge_complete=current[2],unknown=current[3],updated_at=time.time())
            if current!=last:
                dump(destination/'state.json',state);print(json.dumps(state),flush=True);last=current
            assert current[0]<=120 and current[1]<=108 and current[2]<=108, 'Unexpected extra configuration markers'
            if current[:3]==(120,108,108):break
            time.sleep(10)
        command=[sys.executable,str(Path(__file__).with_name('joint_analyze.py')),'--run-dir',str(run),'--data-manifest',str(run/'data/manifest.json')]
        dump(destination/'state.json',dict(status='analyzing',started_at=time.time(),command=command,
            source_sha256={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')}))
        completed=subprocess.run(command,check=False)
        assert completed.returncode==0, 'Strict analysis failed: '+str(completed.returncode)
        audit=read(run/'results/audit.json');assert audit['all_complete'] and audit['target_complete']==120 and audit['safety_complete']==108
        dump(destination/'complete.json',dict(status='complete',returncode=completed.returncode,completed_at=time.time(),audit_sha256=sha(run/'results/audit.json')))
        dump(destination/'state.json',dict(status='complete',completed_at=time.time(),audit_sha256=sha(run/'results/audit.json')))
        print('FINAL_ANALYSIS_COMPLETE',flush=True)
    except Exception as exc:
        dump(destination/'error.json',dict(status='failed',error=repr(exc),traceback=traceback.format_exc(),at=time.time()))
        raise

if __name__=='__main__':main()
