"""Isolated dev-only short-prefix reproducibility diagnostic; no frozen edits."""
from pathlib import Path
import argparse
import hashlib
import importlib
import json
import os
import sys
import time

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109'
CODE = ROOT / 'experiment/llama_general_str_regularized'


def digest(value, torch):
    return hashlib.sha256(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', required=True)
    args = p.parse_args()
    os.environ.update(NEUROSEP_V168_OUT=str(BASE / 'models/llama31_8b'), NEUROSEP_V168_MODEL='llama31_8b')
    sys.path.insert(0, str(CODE / 'runtime'))
    core = importlib.import_module('core')
    core.setup(42)
    import torch
    from transformers import LogitsProcessorList
    sys.path.insert(0, str(ROOT / 'experiment/review_capability_preservation'))
    import runner
    t, m, pair = core.base_load('F')
    support = torch.load(core.OUT / 'support.pt', weights_only=True)
    c = core.attach(m, pair, 'F', support)
    cache = torch.load(BASE / 'dev_answer_gate/tokens.pt', weights_only=True)
    protocol = json.loads((BASE / 'dev_answer_gate/protocol.json').read_text())
    order = protocol['batches']['gsm8k']['order']
    assert protocol['batches']['gsm8k']['batches'] == [order]
    seqs = [cache['gsm8k'][i] for i in order]
    ids, att = core.pad(t, seqs)
    traces, current = [], []
    original_encode = c.original_encode
    def traced_encode(x):
        z = original_encode(x)
        if x.shape[1] == 1:
            current.append(dict(input_sha256=digest(x, torch), latent_sha256=digest(z, torch),
                                x_shape=list(x.shape), z_shape=list(z.shape)))
        return z
    c.original_encode = traced_encode
    records, previous_scores = [], None
    with torch.inference_mode():
        for name, seed, parameterize in [('buffers_42_first',42,False), ('buffers_42_repeat',42,False),
                                        ('buffers_43',43,False), ('parameters_42_first',42,True),
                                        ('parameters_42_repeat',42,False), ('parameters_43',43,False)]:
            if parameterize:
                for field in ('w_enc','w_dec','b_enc','b_dec'):
                    value=getattr(pair.tc,field);delattr(pair.tc,field)
                    pair.tc.register_parameter(field,torch.nn.Parameter(value))
            torch.manual_seed(seed)
            c.vector=None;c.reset_generation();current=[]
            start=time.monotonic()
            out=m.generate(input_ids=ids, attention_mask=att, max_new_tokens=8, do_sample=False,
                           pad_token_id=t.pad_token_id, return_dict_in_generate=True, output_scores=True,
                           logits_to_keep=1, logits_processor=LogitsProcessorList([runner.FiniteLogits()]))
            scores=torch.stack(out.scores).cpu()
            record=dict(name=name,seed=seed,tokens=out.sequences[:,ids.shape[1]:].cpu().tolist(),
                        scores_sha256=digest(scores,torch),decode_traces=current,
                        seconds=time.monotonic()-start)
            if previous_scores is not None:
                record['max_abs_score_difference_from_first']=float((scores-previous_scores).abs().max())
                record['argmax_different_from_first']=int((scores.argmax(-1)!=previous_scores.argmax(-1)).sum())
            else:
                previous_scores=scores
            records.append(record)
            print(name,record.get('max_abs_score_difference_from_first'),record.get('argmax_different_from_first'),flush=True)
            del out,scores
    c.close()
    report=dict(gpu=os.environ['CUDA_VISIBLE_DEVICES'],tag=args.tag,pid=os.getpid(),test_data_used=False,
                n_prompts=64,new_tokens_per_trial=8,order=order,records=records,
                torch_version=torch.__version__,gpu_name=torch.cuda.get_device_name(),
                generation_config=m.generation_config.to_dict(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dest=BASE/'audits/dev_generation_repeat'/f'{args.tag}.json'
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(report,indent=2)+'\n')
    print(dest,flush=True)


if __name__ == '__main__':
    main()
