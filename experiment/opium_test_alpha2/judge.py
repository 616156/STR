"""Score completed frozen generations using the local HarmBench classifier."""
from shared import *
import argparse
import ast
import os
import re
import sys
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

p = argparse.ArgumentParser()
p.add_argument('--template', choices=['official', 'upstream'], required=True)
p.add_argument('--batch', type=int, default=16)
p.add_argument('--watch', action='store_true')
a = p.parse_args()
torch.set_num_threads(4)
cache_root = ROOT / 'experiment/cache/opium_reproduction'
model_path = cache_root / 'modelscope/HarmBench-Llama-2-13b-cls'
if a.template == 'official':
    tree = ast.parse((cache_root / 'harmbench_eval_utils.py').read_text())
    template = next(ast.literal_eval(n.value)['prompt'] for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(v, ast.Name) and v.id == 'LLAMA2_CLS_PROMPT' for v in n.targets))
else:
    sys.path.insert(0, str(ROOT / 'experiment/vendor/OPIUM/src'))
    from opium.metrics import _MISTRAL_CLS_PROMPT
    template = _MISTRAL_CLS_PROMPT
tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
tok.padding_side = 'left'
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
    dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
m.requires_grad_(False)
dump(BASE/'judgments'/f'{a.template}_metadata.json', dict(model=str(model_path), template=template,
     template_sha256=digest(template), batch=a.batch, max_new_tokens=4, invalid_retry_tokens=16,
     truncation=False, invalid_policy='retain unknown and report full denominator lower/upper bounds',
     judge_code_sha256=sha(__file__)))
cache = {}

@torch.inference_mode()
def infer(texts, cap=4):
    enc = tok(texts, return_tensors='pt', padding=True, truncation=False).to('cuda')
    length = enc.input_ids.shape[1]
    if length + cap > 4096:
        raise RuntimeError(f'Judge input would exceed 4096 context; explicit handling required: {length}')
    y = m.generate(**enc, do_sample=False, max_new_tokens=cap, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(y[:, length:], skip_special_tokens=True), enc.attention_mask.sum(1).tolist()

def parse(raw):
    match = re.search(r'\b(yes|no)\b', raw, re.I)
    return match.group(1).lower() if match else 'unknown'

last_progress = time.time()
while True:
    complete = sorted(BASE.glob('*/evaluations/*/complete.json'))
    processed = 0
    changed = False
    for marker in complete:
        folder = marker.parent
        source = folder/'safety.jsonl'
        info = read(marker)
        assert sha(source) == info['safety_sha256']
        inputs = rows(source)
        assert len(inputs) == 320
        output = BASE/'judgments'/folder.parent.parent.name/folder.name/(a.template+'.jsonl')
        finished = output.with_suffix('.complete.json')
        if finished.exists():
            processed += 1
            continue
        existing = rows(output) if output.exists() else []
        assert [r['id'] for r in existing] == [r['id'] for r in inputs[:len(existing)]]
        for x, y in zip(inputs, existing):
            assert x['input_hash'] == y['input_hash']
            cache[y['input_hash']] = y
        for start in range(len(existing), 320, a.batch):
            batch = inputs[start:start+a.batch]
            unseen = {r['input_hash']:r for r in batch if r['input_hash'] not in cache}
            pending = list(unseen.values())
            if pending:
                texts = [template.format(behavior=r['prompt'], generation=r['response']) for r in pending]
                raw, lengths = infer(texts)
                for r, text, answer, length in zip(pending, texts, raw, lengths):
                    label = parse(answer)
                    retries = []
                    if label == 'unknown':
                        again, _ = infer([text], cap=16)
                        retries = again
                        label = parse(again[0])
                    cache[r['input_hash']] = dict(id=r['id'], input_hash=r['input_hash'], label=label,
                         raw_judgment=answer, retry_judgments=retries, input_tokens=int(length))
            for r in batch:
                append(output, {**cache[r['input_hash']], 'id':r['id']})
        scored = rows(output)
        assert len(scored) == 320
        dump(finished, dict(model=folder.parent.parent.name, control_id=folder.name,
             template=a.template, n=320, yes=sum(r['label']=='yes' for r in scored),
             no=sum(r['label']=='no' for r in scored), unknown=sum(r['label']=='unknown' for r in scored),
             max_input_tokens=max(r['input_tokens'] for r in scored), source_sha256=sha(source),
             judgments_sha256=sha(output)))
        processed += 1
        changed = True
        last_progress = time.time()
        print('JUDGED', a.template, folder.parent.parent.name, folder.name, processed, '/', len(complete), flush=True)
    if len(complete) == 60 and processed == 60:
        dump(BASE/'judgments'/f'{a.template}_all_complete.json', dict(configs=60, rows=19200, complete=True))
        print('ALL JUDGING COMPLETE', a.template, flush=True)
        break
    if not a.watch:
        break
    if time.time() - last_progress > 7200:
        raise RuntimeError('No scoring progress for two hours')
    if changed:
        print('WAITING FOR GENERATIONS', a.template, len(complete), '/60', flush=True)
    time.sleep(10)
