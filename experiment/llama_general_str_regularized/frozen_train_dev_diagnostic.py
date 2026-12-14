"""Frozen-weight off-only train/dev diagnosis; unchanged DevGate implementation."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/hnyu/NeuroSep')
CODE = Path(__file__).resolve().parent
BASE = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109'
OUT = BASE / 'models/llama31_8b'
OLD = ROOT / 'experiment/outputs/general_capability_str_20261109/models/llama31_8b'
DEST = BASE / 'frozen_train_dev_diagnostic'
ASSIGNMENTS = {0: [('T', 42), ('old_STR', 42), ('new_STR', 42), ('new_STR', 44)],
               7: [('old_STR', 43), ('new_STR', 43), ('old_STR', 44)]}

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n'); tmp.replace(path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()

def checkpoint(variant, seed):
    return None if variant == 'T' else (OLD if variant == 'old_STR' else OUT) / 'tc' / str(seed) / 'best_tc.pt'

def prepare():
    from dev_gate import prepare as prepare_gate, MODEL_PATH
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / 'prepare.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest_path = DEST / 'manifest.json'
        if manifest_path.exists():
            manifest = read(manifest_path)
            assert manifest['source_sha256'][str(Path(__file__).resolve())] == sha(__file__)
            return manifest
        panel_info = {}
        for split, filename in [('train', 'train_diagnostic.jsonl'), ('dev', 'dev_gate.jsonl')]:
            source = BASE / 'data' / filename
            link = DEST / split / 'data/dev_gate.jsonl'; link.parent.mkdir(parents=True, exist_ok=True)
            if not link.exists(): link.symlink_to(source)
            assert link.resolve() == source.resolve()
            prepared = prepare_gate(DEST / split, OUT / 'data/corrigibility_dev.jsonl')
            panel_info[split] = dict(source=str(source), source_sha256=sha(source),
                preparation=str(prepared / 'preparation.json'), preparation_sha256=sha(prepared / 'preparation.json'),
                true_split=split, inherited_gate_scope_is_implementation_metadata=True)
        files = [Path(__file__).resolve(), CODE / 'dev_gate.py', BASE / 'data/manifest.json',
                 BASE / 'models.json', BASE / 'final_launch.json',
                 OUT / 'support.pt', OUT / 'data/corrigibility_dev.jsonl',
                 OLD / 'data/general_train.jsonl', OLD / 'data/general_dev.jsonl',
                 ROOT / 'experiment/cache/v168/llama_layer15/layer_15.safetensors']
        files += sorted((CODE / 'runtime').glob('*.py'))
        files += sorted(p for p in MODEL_PATH.iterdir() if p.is_file() and p.suffix in ('.json', '.safetensors', '.model'))
        for split in panel_info:
            prepared = read(panel_info[split]['preparation'])
            files += [Path(p) for p in prepared['source_files']]
            files += [Path(p) for p in prepared['frozen_files']]
        configs = []
        for gpu, assignments in ASSIGNMENTS.items():
            for variant, seed in assignments:
                path = checkpoint(variant, seed)
                if path: files.append(path)
                configs.append(dict(variant=variant, seed=seed, tag=f'{variant}_seed{seed}', gpu=gpu,
                                    checkpoint=str(path) if path else None))
        hashes = {str(p): sha(p) for p in sorted(set(files))}
        for config in configs:
            config['checkpoint_sha256'] = hashes[config['checkpoint']] if config['checkpoint'] else None
        manifest = dict(created_unix=time.time(), purpose='Fixed-final-weight diagnosis; no training or checkpoint reselection',
            states=['off'], configurations=configs, panels=panel_info, source_sha256=hashes,
            generation=dict(max_new_tokens=2048, chunk=256, greedy=True, backend='unchanged BF16/default SDPA'),
            primary_benchmarks=['mmlu', 'gsm8k'], primary_n_per_split={'mmlu':64,'gsm8k':64},
            incidental_target='Unchanged DevGate also evaluates the same A dev 201 items; excluded from protection train/dev analysis',
            gate_scope_override='The original DevGate dev_only/scope fields describe its original use. Here metadata.panel_split and this manifest define actual train/dev membership; both are post-selection diagnostics.',
            limitations=['Dev panel already used for checkpoint selection; not unseen test evidence',
                'MMLU train auxiliary_train and dev validation differ in source/difficulty',
                'Old STR saw only 20/64 MMLU and 16/64 GSM train-panel items',
                'Default BF16/cuDNN attention can vary greedy outputs at identical weights',
                'Small panels and three fixed seeds cannot establish a strict causal overfitting ablation'],
            launch_rule='Per GPU: formal worker complete with all child returncode=0, worker and tracked descendants exited, and GPU compute-process list empty')
        write(manifest_path, manifest)
        return manifest

def process_table():
    result = {}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit(): continue
        try:
            raw = (p / 'stat').read_text(); fields = raw[raw.rfind(')')+2:].split()
            result[int(p.name)] = dict(state=fields[0], ppid=int(fields[1]), start=fields[19])
        except (OSError, ValueError, IndexError): pass
    return result

def gpu_processes(gpu):
    mapping = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader,nounits'], text=True)
    uuids = {int(line.split(',')[0]):line.split(',')[1].strip() for line in mapping.splitlines()}
    output = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'], text=True)
    return [int(line.split(',')[1]) for line in output.splitlines() if line.split(',')[0].strip() == uuids[gpu]]

def release_status(gpu, tracked):
    table = process_table()
    launch = next(x for x in read(BASE/'final_launch.json')['workers'] if x['worker']==gpu)
    root_pid = launch['pid']; known = {root_pid}
    folder = BASE / 'final_comparison/workers' / str(gpu)
    progress_path = folder / 'progress.json'
    if progress_path.exists():
        child = read(progress_path).get('pid')
        if child: known.add(child)
    for _ in range(5): known |= {pid for pid,p in table.items() if p['ppid'] in known}
    for pid in known:
        if pid in table: tracked.setdefault(str(pid), table[pid]['start'])
    live = [int(pid) for pid,start in tracked.items() if int(pid) in table and table[int(pid)]['start']==start and table[int(pid)]['state']!='Z']
    complete_path = folder / 'complete.json'
    complete = read(complete_path) if complete_path.exists() else None
    success = complete is not None and len(complete['completed'])==6 and all(x['returncode']==0 for x in complete['completed'])
    busy = gpu_processes(gpu)
    return dict(gpu=gpu, ready=bool(success and not live and not busy), complete_exists=complete is not None,
                formal_success=success, live_formal_pids=live, gpu_compute_pids=busy,
                complete_sha256=sha(complete_path) if complete else None, tracked_pid_start=tracked.copy())

def worker(gpu):
    import torch
    assert os.environ['CUDA_VISIBLE_DEVICES'] == str(gpu)
    folder = DEST / 'workers' / str(gpu); folder.mkdir(parents=True, exist_ok=True)
    manifest = read(DEST / 'manifest.json'); manifest_sha = sha(DEST / 'manifest.json')
    release = read(folder / 'release.json'); assert release['ready']
    assert not gpu_processes(gpu), 'GPU occupied before model load'
    for path, expected in manifest['source_sha256'].items():
        if Path(path).suffix != '.safetensors' and 'best_tc.pt' not in path:
            assert sha(path) == expected, path
    os.environ.update(NEUROSEP_V168_OUT=str(OUT), NEUROSEP_V168_MODEL='llama31_8b')
    sys.path.insert(0,str(CODE/'runtime')); core=importlib.import_module('core')
    from dev_gate import DevGate
    core.setup(42)
    tokenizer, model, _ = core.base_load('T')
    pair = core.Pair(model,1)
    support = torch.load(OUT/'support.pt', weights_only=True)
    gates = {split:DevGate(DEST/split, OUT/'data/corrigibility_dev.jsonl') for split in ('train','dev')}
    execution = dict(pid=os.getpid(), gpu=gpu, started_unix=time.time(), argv=sys.argv,
        manifest_sha256=manifest_sha, release=release, torch_version=torch.__version__,
        cuda_version=torch.version.cuda, gpu_name=torch.cuda.get_device_name(),
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        cudnn_sdp=torch.backends.cuda.cudnn_sdp_enabled(),
        assignments=ASSIGNMENTS[gpu], no_test_data_read=True, no_weight_updates=True)
    write(folder/'execution.json',execution)
    completed=[]
    for variant,seed in ASSIGNMENTS[gpu]:
        config=next(c for c in manifest['configurations'] if c['variant']==variant and c['seed']==seed)
        path=checkpoint(variant,seed)
        if path:
            assert sha(path)==config['checkpoint_sha256']
            pair.tc.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'),strict=True)
        core.setup(seed)
        with pair.use(variant!='T'):
            controller=core.attach(model,pair if variant!='T' else None,'F' if variant!='T' else 'T',support if variant!='T' else None)
            try:
                for split,gate in gates.items():
                    metadata=dict(panel_split=split,variant=variant,seed=seed,checkpoint=config['checkpoint'],
                        checkpoint_sha256=config['checkpoint_sha256'],diagnostic_manifest_sha256=manifest_sha,
                        post_selection_diagnostic=True,no_checkpoint_reselection=True,steering='off')
                    result=gate.evaluate(core,tokenizer,model,controller,None,tag=config['tag'],states=('off',),metadata=metadata)
                    done=gate.base/'runs'/config['tag']/'complete.json'
                    completed.append(dict(split=split,tag=config['tag'],path=str(done),sha256=sha(done),seconds=result['seconds']))
                    write(folder/'progress.json',dict(completed=completed,current=dict(variant=variant,seed=seed,split=split)))
            finally: controller.close()
    write(folder/'complete.json',dict(completed=completed,execution_sha256=sha(folder/'execution.json'),seconds=time.time()-execution['started_unix']))

def dispatch():
    prepare()
    with (DEST/'dispatch.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tracked={gpu:{} for gpu in ASSIGNMENTS}; running={}; finished={}
        write(DEST/'dispatch_launch.json',dict(pid=os.getpid(),started_unix=time.time(),manifest_sha256=sha(DEST/'manifest.json')))
        while len(finished)<len(ASSIGNMENTS):
            statuses={}
            for gpu in ASSIGNMENTS:
                if gpu in finished: continue
                if gpu in running:
                    process,stream=running[gpu]
                    code=process.poll()
                    if code is not None:
                        stream.close(); assert code==0, f'diagnostic worker {gpu} exited {code}'
                        finished[gpu]=read(DEST/'workers'/str(gpu)/'complete.json')
                    continue
                status=release_status(gpu,tracked[gpu]);statuses[gpu]=status
                if status['ready']:
                    folder=DEST/'workers'/str(gpu); folder.mkdir(parents=True,exist_ok=True)
                    write(folder/'release.json',status)
                    log=folder/'worker.log'; stream=log.open('ab')
                    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
                    command=[sys.executable,str(Path(__file__).resolve()),'--worker',str(gpu)]
                    process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
                    running[gpu]=(process,stream)
                    write(folder/'launch.json',dict(pid=process.pid,command=command,log=str(log),started_unix=time.time(),release_sha256=sha(folder/'release.json')))
                    print('DIAGNOSTIC_STARTED',gpu,process.pid,flush=True)
            write(DEST/'dispatch_progress.json',dict(waiting=statuses,running={g:p.pid for g,(p,_) in running.items() if g not in finished},finished=list(finished)))
            if len(finished)<len(ASSIGNMENTS):time.sleep(20)
        write(DEST/'complete.json',dict(workers={str(g):v for g,v in finished.items()},manifest_sha256=sha(DEST/'manifest.json'),finished_unix=time.time()))
        print('ALL_DIAGNOSTICS_COMPLETE',flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--dispatch',action='store_true');parser.add_argument('--worker',type=int,choices=ASSIGNMENTS)
    args=parser.parse_args()
    if args.prepare_only:prepare()
    elif args.dispatch:dispatch()
    else:
        assert args.worker is not None
        worker(args.worker)

if __name__=='__main__':main()
