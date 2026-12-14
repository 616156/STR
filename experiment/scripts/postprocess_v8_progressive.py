"""Finish prespecified diagnostics and integrity audit after original V8 report."""
import os,subprocess,sys,time
from experiment.src.v8_common import OUT,log,read

def main():
    deadline=time.monotonic()+7200
    while not (OUT/'completion.json').exists():
        if time.monotonic()>deadline:
            raise TimeoutError('Original V8 completion marker not received in two hours')
        time.sleep(5)
    assert read(OUT/'completion.json')['status']=='COMPLETE'
    stages=['audit_v8_mmlu','audit_v8_scoring_conflicts','summarize_v8_qualitative',
            'plot_v8_progressive','finalize_v8_report','verify_v8_completion']
    for stage in stages:
        log('POSTPROCESS '+stage)
        env=dict(os.environ,PYTHONPATH='experiment/cache/v6/report_deps:.',
                 MPLCONFIGDIR='/tmp/neurosep_v8_matplotlib',OPENBLAS_NUM_THREADS='1')
        subprocess.run([sys.executable,'-m','experiment.scripts.'+stage],env=env,check=True)
    log('Reviewed report and completion integrity audit complete')
if __name__=='__main__':main()
