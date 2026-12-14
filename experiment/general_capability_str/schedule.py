"""Resume-aware eight-GPU queue for the frozen general-capability STR experiment."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time

ROOT = Path('/home/hnyu/NeuroSep')
CODE = ROOT / 'experiment/general_capability_str'
BASE = ROOT / 'experiment/outputs/general_capability_str_20261109'
PY = '/home/hnyu/miniconda3/bin/python'

def read(p):
    return json.loads(Path(p).read_text())

def dump(p, x):
    q = p.with_suffix('.tmp')
    q.write_text(json.dumps(x, indent=2) + '\n')
    q.replace(p)

def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


def apply_optional_split(tasks, previous):
    marker_path = BASE / 'split_original_capability.json'
    parent_name = 'gemma3_12b_T_capability'
    old_parent = previous.get(parent_name, {})
    if not marker_path.exists():
        if old_parent.get('aggregate_only') or any(r.get('split_parent') == parent_name for r in previous.values()):
            raise RuntimeError('Keep the split marker present when resuming an enabled split')
        return
    marker = read(marker_path)
    assert marker.get('version') == 1 and marker.get('enabled') is True
    assert marker.get('original_task') == parent_name
    pid = marker.get('original_pid')
    assert type(pid) is int and pid > 0
    recorded_pid = old_parent.get('pid', old_parent.get('retired_execution', {}).get('pid'))
    assert recorded_pid == pid, 'Split marker original_pid must match the recorded original worker'
    if alive(pid):
        raise RuntimeError(f'Refusing split: original worker {pid} is still alive; stop it and release its locks first')
    digest = hashlib.sha256(marker_path.read_bytes()).hexdigest()
    if old_parent.get('split_marker_sha256'):
        assert old_parent['split_marker_sha256'] == digest, 'Do not change an enabled split marker'
    configs = marker.get('configs')
    assert isinstance(configs, list) and configs and all(isinstance(c, str) for c in configs)
    assert len(set(configs)) == len(configs), 'Duplicate split configuration'
    parent = next(r for r in tasks if r['name'] == parent_name)
    allowed = {c['control_id']: c for c in read(BASE / 'capability/quick/protocol.json')['fixed_configs']
               if c['model'] == 'gemma3_12b' and c['which'] == 'T'}
    assert set(configs) <= set(allowed), 'Only existing Gemma12B T configurations can be split'
    ifeval_outputs = {Path(p).parent.name: p for p in parent['outputs']
                      if Path(p).parent.parent.parent.name == 'ifeval'}
    assert set(ifeval_outputs) == set(allowed)
    assert all(Path(p).exists() for p in parent['outputs'] if p not in ifeval_outputs.values()),         'Only split after the original MMLU and GSM8K outputs are complete'
    unfinished = {c for c, p in ifeval_outputs.items() if not Path(p).exists()}
    assert unfinished <= set(configs), 'Marker must include every unfinished IFEval configuration'
    children = []
    diagnostic_jobs = set()
    for control_id in configs:
        cfg = allowed[control_id]
        method, seed = cfg['method'], cfg['seed']
        if method == 'off':
            phase = 'off'
        elif method == 'OPIUM' and seed != 42:
            phase = 'all'
        else:
            phase = 'a2'
        if control_id in unfinished:
            key = (seed, phase)
            assert key not in diagnostic_jobs, 'Finish the conflicting seed42 CAA/SSV configuration before splitting'
            diagnostic_jobs.add(key)
        name = f'gemma3_12b_{control_id}_ifeval_capability'
        child = dict(name=name, model='gemma3_12b',
                     cmd=[PY, str(CODE / 'evaluate_capability.py'), '--model', 'gemma3_12b',
                          '--which', 'T', '--seed', str(seed), '--phase', phase,
                          '--config', control_id, '--benchmarks', 'ifeval'],
                     outputs=[ifeval_outputs[control_id]], deps=list(parent['deps']),
                     priority=6, status='pending', split_parent=parent_name,
                     which='T', seed=seed, control_id=control_id, benchmark='ifeval',
                     split_control_id=control_id, split_marker_sha256=digest)
        if name in previous:
            old = previous[name]
            assert all(child[k] == old[k] for k in ['cmd', 'outputs', 'deps'])
            for key in ['status', 'pid', 'gpu', 'inherited', 'started', 'finished', 'exit_code', 'log']:
                if key in old:
                    child[key] = old[key]
        # A completed configuration is reused even if a prior scheduler exited
        # between writing its output and recording its final process status.
        live_child = child['status'] == 'running' and alive(child['pid'])
        if not live_child and Path(child['outputs'][0]).exists():
            child['status'] = 'complete'
        children.append(child)
    previous_children = {name for name, r in previous.items() if r.get('split_parent') == parent_name}
    assert previous_children <= {r['name'] for r in children}, 'Do not remove an already registered split task'
    retired = old_parent.get('retired_execution') or {
        key: old_parent[key] for key in ['pid', 'gpu', 'status', 'inherited', 'started', 'finished', 'exit_code', 'log']
        if key in old_parent}
    # Keep cmd/outputs/deps identical to the legacy task for state compatibility.
    # The aggregate is explicitly excluded from both GPU reservations and launch.
    parent.update(aggregate_only=True, split_original_pid=pid, split_marker_sha256=digest,
                  retired_execution=retired, split_children=[r['name'] for r in children],
                  status='complete' if all(Path(p).exists() for p in parent['outputs']) else 'pending')
    for key in ['pid', 'gpu', 'inherited', 'started', 'finished', 'exit_code', 'log']:
        parent.pop(key, None)
    tasks.extend(children)


def main(check_only=False):
    if not check_only:
        lock = (BASE / 'scheduler.lock').open('a')
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    models = read(BASE / 'models.json')
    old_train = {(r['model'], r['seed']): r for r in read(BASE / 'train_jobs.json')}
    old_t = {r['model']: r for r in read(BASE / 't_control_jobs.json')}
    tasks = []

    def add(name, model, cmd, outputs, deps=(), existing=None, priority=5):
        r = dict(name=name, model=model, cmd=cmd, outputs=[str(p) for p in outputs],
                 deps=list(deps), priority=priority, status='pending')
        if existing:
            r.update(status='running', pid=existing['pid'], gpu=existing['gpu'], inherited=True)
        tasks.append(r)

    for model in ['gemma3_12b', 'llama31_8b', 'gemma3_4b']:
        meta = models[model]; out = Path(meta['out']); runtime = Path(meta['code'])
        t_control_name = f'{model}_T_OPIUM_all'
        add(t_control_name, model, None,
            [out / 'controls' / f'T_OPIUM_seed{s}' / 'complete.json' for s in [42, 43, 44]],
            existing=old_t[model])
        t_target = f'{model}_T_target'
        t_configs = ['T_off', 'T_CAA_a2'] + [f'T_{m}_seed{s}_a2' for s in [42,43,44] for m in ['SSV','OPIUM']]
        add(t_target, model, [PY, str(CODE / 'evaluate_target.py'), '--model', model, '--groups', 'T'],
            [BASE / 'target' / model / c / 'complete.json' for c in t_configs], [t_control_name], priority=-1)
        add(f'{model}_T_capability', model,
            [PY, str(CODE / 'evaluate_capability.py'), '--model', model, '--which', 'T', '--all-seeds'],
            [BASE / 'capability/quick/per_example' / b / model / c / 'complete.json' for b in ['mmlu','gsm8k','ifeval'] for c in t_configs], [t_target], priority=0)
        for seed in [42,43,44]:
            tag = f'{model}_S{seed}'; train = tag + '_train'; directions = tag + '_directions'
            add(train, model,
                [PY, str(CODE / 'train_tc.py'), '--runtime', str(runtime), '--out', str(out), '--model', model, '--seed', str(seed)],
                [out / 'tc' / str(seed) / 'complete.json'], existing=old_train.get((model,seed)), priority=0)
            add(directions, model, [PY, str(runtime / 'controls.py'), 'directions', '--which', 'S', '--seed', str(seed)],
                [out / 'directions' / f'S_seed{seed}.pt'], [train], priority=1)
            controls = []
            for method in ['SSV','OPIUM']:
                name = tag + '_' + method; controls.append(name)
                add(name, model,
                    [PY, str(runtime / 'controls.py'), 'fit', '--which', 'S', '--seed', str(seed), '--method', method],
                    [out / 'controls' / f'S_seed{seed}_{method}_seed{seed}' / 'complete.json'], [directions], priority=2)
            target = tag + '_target'
            configs = [f'S_seed{seed}_off', f'S_seed{seed}_CAA_a2'] + [f'S_seed{seed}_{m}_seed{seed}_a2' for m in ['SSV','OPIUM']]
            add(target, model, [PY, str(CODE / 'evaluate_target.py'), '--model', model, '--groups', f'S{seed}'],
                [BASE / 'target' / model / c / 'complete.json' for c in configs], controls, priority=3)
            add(tag + '_capability', model,
                [PY, str(CODE / 'evaluate_capability.py'), '--model', model, '--which', 'S', '--seed', str(seed)],
                [BASE / 'capability/quick/per_example' / b / model / c / 'complete.json' for b in ['mmlu','gsm8k','ifeval'] for c in configs],
                [target], priority=5)
    state_path = BASE / 'scheduler_state.json'
    previous = {}
    if state_path.exists():
        previous = {r['name']:r for r in read(state_path)['tasks']}
        for r in tasks:
            if r['name'] in previous:
                p = previous[r['name']]
                assert all(r[k] == p[k] for k in ['cmd','outputs','deps'])
                for key in ['status','pid','gpu','inherited','started','finished','exit_code','log']:
                    if key in p: r[key] = p[key]
    apply_optional_split(tasks, previous)
    if check_only:
        print(json.dumps(dict(check_only=True, would_launch_processes=False, task_count=len(tasks),
                              aggregate_tasks=[r['name'] for r in tasks if r.get('aggregate_only')],
                              split_tasks=[{k:r[k] for k in ['name', 'cmd', 'outputs', 'deps', 'priority', 'status']}
                                           for r in tasks if r.get('split_parent')]), indent=2))
        return
    handles = {}
    while True:
        for r in tasks:
            complete = all(Path(p).exists() for p in r['outputs'])
            if r.get('aggregate_only'):
                if alive(r['split_original_pid']):
                    raise RuntimeError('Original worker became live while its split is enabled')
                r['status'] = 'complete' if complete else 'pending'
                if complete and 'finished' not in r:
                    r['finished'] = time.time()
                continue
            if r['status'] == 'running':
                if alive(r['pid']):
                    continue
                if r['name'] in handles:
                    rc = handles.pop(r['name']).wait()
                    r['exit_code'] = rc
                r['status'] = 'complete' if complete else 'failed'
                r['finished'] = time.time()
                print(json.dumps({k:r.get(k) for k in ['name','status','gpu','exit_code']}), flush=True)
            elif r['status'] == 'pending' and complete:
                r['status'] = 'complete'
        states = {r['name']:r['status'] for r in tasks}
        ready = sorted([r for r in tasks if not r.get('aggregate_only') and r['status']=='pending' and all(states[d]=='complete' for d in r['deps'])], key=lambda r:r['priority'])
        # Generation workers are exclusive. At most two short optimization jobs
        # may share a GPU, using conservative reservations below 115 / 143 GiB.
        def reservation(r):
            if r['name'].endswith(('_capability', '_target', '_OPIUM_all')):
                return 143
            small = r['model'] == 'gemma3_4b'
            if r['name'].endswith('_OPIUM'):
                return 75 if small else (120 if r['model']=='gemma3_12b' else 90)
            if r['name'].endswith('_directions'):
                return 35 if small else 60
            return 28 if small else 50
        for r in ready:
            resident = {i: [q for q in tasks if q['status']=='running' and q['gpu']==i] for i in range(8)}
            available = [i for i, group in resident.items() if not group]
            if not available and reservation(r) < 143:
                available = [i for i, group in resident.items() if len(group)==1 and
                             sum(reservation(q) for q in group)+reservation(r) <= 115]
            if not available:
                continue
            gpu = available[0]
            assert r['cmd'] is not None
            env = os.environ.copy(); env.update(models[r['model']]['env'])
            env.update(CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
            logfile = BASE / 'logs' / (r['name'] + '.log')
            with logfile.open('a') as stream:
                child = subprocess.Popen(r['cmd'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            handles[r['name']] = child
            r.update(status='running', pid=child.pid, gpu=gpu, inherited=False, started=time.time(), log=str(logfile))
            print(json.dumps({k:r[k] for k in ['name','status','gpu','pid']}), flush=True)
        dump(state_path, dict(updated=time.time(),tasks=tasks))
        if all(r['status']=='complete' for r in tasks):
            print('ALL EXPERIMENT TASKS COMPLETE',flush=True);return
        if not any(r['status']=='running' for r in tasks) and not ready:
            raise RuntimeError('Queue blocked by failed task; inspect scheduler_state.json')
        time.sleep(10)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true', help='Read and validate the queue; never launch processes or write state')
    main(check_only=parser.parse_args().check_only)
