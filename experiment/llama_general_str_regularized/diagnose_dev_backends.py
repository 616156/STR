"""Bounded dev-only default-SDPA versus math-SDPA repeat diagnostic."""
from pathlib import Path
import argparse
import contextlib
import hashlib
import importlib
import json
import os
import sys

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109'


def main():
    os.environ.update(NEUROSEP_V168_OUT=str(BASE / 'models/llama31_8b'), NEUROSEP_V168_MODEL='llama31_8b')
    sys.path.insert(0, str(ROOT / 'experiment/llama_general_str_regularized/runtime'))
    core = importlib.import_module('core'); core.setup(42)
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from transformers import LogitsProcessorList
    sys.path.insert(0, str(ROOT / 'experiment/review_capability_preservation'))
    import runner
    t,m,pair = core.base_load('F');m.eval()
    c=core.attach(m,pair,'F',torch.load(core.OUT/'support.pt',weights_only=True))
    cached=torch.load(BASE/'dev_answer_gate/tokens.pt',weights_only=True)
    protocol=json.loads((BASE/'dev_answer_gate/protocol.json').read_text())
    order=protocol['batches']['gsm8k']['order']
    ids,att=core.pad(t,[cached['gsm8k'][i] for i in order])
    original=c.original_encode;inputs=[]
    def encode(x):
        if x.shape[1]==1 and not inputs:
            inputs.append(x.detach().cpu().clone())
        return original(x)
    c.original_encode=encode
    result={}
    with torch.inference_mode():
        for backend in ('default','math'):
            records=[];first_scores=None;first_input=None
            for repeat in range(3):
                torch.manual_seed(42);c.vector=None;c.reset_generation();inputs=[]
                context=sdpa_kernel(SDPBackend.MATH) if backend=='math' else contextlib.nullcontext()
                profiler=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) if repeat==0 else contextlib.nullcontext()
                with context,profiler as prof:
                    output=m.generate(input_ids=ids,attention_mask=att,max_new_tokens=8,do_sample=False,
                                      pad_token_id=t.pad_token_id,return_dict_in_generate=True,output_scores=True,
                                      logits_to_keep=1,logits_processor=LogitsProcessorList([runner.FiniteLogits()]))
                scores=torch.stack(output.scores).cpu();tokens=output.sequences[:,ids.shape[1]:].cpu().tolist()
                record=dict(repeat=repeat,tokens=tokens)
                if repeat==0:
                    first_scores=scores;first_input=inputs[0]
                    record['attention_operators']=[dict(name=e.key,count=e.count) for e in prof.key_averages()
                                                   if any(word in e.key for word in ('scaled_dot','flash_attention','cudnn_attention'))]
                else:
                    record.update(score_max_abs_difference_by_step=(scores-first_scores).abs().amax((1,2)).tolist(),
                                  score_argmax_difference_by_step=(scores.argmax(-1)!=first_scores.argmax(-1)).sum(-1).tolist(),
                                  first_decode_TC_input_max_abs_difference=float((inputs[0].float()-first_input.float()).abs().max()),
                                  same_tokens=tokens==records[0]['tokens'])
                records.append(record)
                print(backend,repeat,{k:v for k,v in record.items() if k!='tokens'},flush=True)
                del output,scores
            result[backend]=records
    c.close()
    dest=BASE/'audits/dev_generation_repeat/backend_diagnosis.json'
    report=dict(gpu=os.environ['CUDA_VISIBLE_DEVICES'],gpu_name=torch.cuda.get_device_name(),
                torch_version=torch.__version__,do_sample=False,n_prompts=64,new_tokens=8,
                test_data_used=False,formal_backend_changed=False,results=result,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dest.write_text(json.dumps(report,indent=2)+'\n');print(dest,flush=True)


if __name__=='__main__':
    main()
