"""Run one GPU task with an exclusive job lock and persistent timing/argv logs."""
from __future__ import annotations
import argparse, datetime, fcntl, hashlib, json, os, subprocess, sys, time
from pathlib import Path

ROOT=Path('/home/hnyu/NeuroSep')
OUT=ROOT/'experiment/outputs/reviewer2_joint_format_v2_20261111'

def stamp(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(path, value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',required=True,type=int)
    p.add_argument('--job',required=True)
    p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args();cmd=a.command[1:] if a.command[:1]==['--'] else a.command
    if not cmd: p.error('a command is required')
    if Path(a.job).name!=a.job:p.error('job must be a plain identifier')
    folder=OUT/'jobs'/a.job;folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'job.lock').open('a')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    destination=folder/'status.json'
    if destination.exists():
        old=json.loads(destination.read_text())
        if old.get('exit_code')==0 and old['argv']==cmd and old['gpu']==a.gpu:
            print(json.dumps({'job':a.job,'status':'already completed','status_path':str(destination)}),flush=True);return
        raise RuntimeError('Existing incomplete/different job: preserve it and choose a new attempt identifier')
    sources={}
    for arg in cmd:
        candidate=Path(arg)
        if not candidate.is_absolute():candidate=ROOT/candidate
        if candidate.is_file() and candidate.suffix=='.py':sources[str(candidate)]=hashlib.sha256(candidate.read_bytes()).hexdigest()
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(a.gpu);env['PYTHONUNBUFFERED']='1';env['TOKENIZERS_PARALLELISM']='false'
    record={'job':a.job,'gpu':a.gpu,'argv':cmd,'cwd':str(ROOT),'started_utc':stamp(),'launcher_pid':os.getpid(),'source_hashes_at_start':sources,'status':'running'}
    start=time.monotonic()
    with (folder/'stdout.log').open('w') as log:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        record['pid']=proc.pid;save(destination,record)
        print(json.dumps(record,ensure_ascii=False),flush=True)
        try:code=proc.wait()
        except BaseException:
            record.update(status='launcher_interrupted',elapsed_seconds=time.monotonic()-start)
            save(destination,record);raise
    seconds=time.monotonic()-start
    record.update(status='complete' if code==0 else 'failed',exit_code=code,finished_utc=stamp(),elapsed_seconds=seconds,allocated_gpu_hours=seconds/3600)
    save(destination,record);print(json.dumps(record,ensure_ascii=False),flush=True)
    sys.exit(code)

if __name__=='__main__':main()
