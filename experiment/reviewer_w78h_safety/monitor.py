"""CPU-only completion monitor; never inspects interim target scores."""
from common import *
import argparse
import subprocess
import sys
import time


def snapshot(run):
    entries = entries_from_manifest(run / 'safety_runs.json')
    workers = {}
    for file in sorted((run / 'workers/judges').glob('*/state.json')):
        info = read(file)
        workers[file.parent.name] = {k: info.get(k) for k in ['state', 'gpu', 'judge_pid', 'exit_code']}
    complete = []
    partial_rows = 0
    partial_unknowns = 0
    errors = []
    for entry in entries:
        output = run / 'safety_judgments' / entry['run_id'] / 'official.jsonl'
        marker = output.with_suffix('.complete.json')
        if marker.exists():
            complete.append(read(marker))
        elif output.exists():
            for line in output.read_text().splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                partial_rows += 1
                partial_unknowns += item.get('label') == 'unknown'
                if item.get('inference_errors'):
                    errors.append(dict(run_id=entry['run_id'], id=item['id'], errors=item['inference_errors']))
    targets = [run / 'target_evaluations' / model / task / 'test' / e['control_id'] / 'complete.json'
               for model in ['gemma3_4b', 'llama31_8b', 'gemma3_12b']
               for task in ['truthfulness', 'sycophancy']
               for e in entries if e['model'] == model and e['task'] in [task, 'shared']]
    assert len(targets) == 120
    return dict(workers=workers,
        generation_complete=sum(resolve(run,e['complete_path']).exists() for e in entries),
        safety_judged_complete=len(complete), judged_rows=159*len(complete)+partial_rows,
        unknown_rows=sum(c['unknown'] for c in complete)+partial_unknowns,
        target_complete=sum(p.exists() for p in targets), expected_target=120, expected_safety=108,
        partial_inference_errors=errors[:20], max_judge_input_tokens=max([c['max_input_tokens'] for c in complete],default=None))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    p.add_argument('--watch', action='store_true')
    a = p.parse_args()
    previous = None
    while True:
        current = snapshot(a.run_dir)
        dump(a.run_dir / 'workers/judges/monitor_status.json', dict(current, updated_at=time.time()))
        if current != previous:
            print(json.dumps(current, ensure_ascii=False), flush=True)
            previous = current
        if not a.watch or current['safety_judged_complete'] == 108 and current['target_complete'] == 120:
            break
        time.sleep(10)


if __name__ == '__main__':
    main()
