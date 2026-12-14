"""Offline weight-index validation and one GPU generation per downloaded model."""
import gc
import json
import math
import os
from pathlib import Path
import time

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import torch
import transformers
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2] / 'experiment/cache/models'
EXPECTED = {
    'Llama-3.1-8B-Instruct': ('llama', 32, 4096),
    'Llama-3.2-3B-Instruct': ('llama', 28, 3072),
    'Qwen2.5-7B-Instruct': ('qwen2', 28, 3584),
}


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in {'2', '3', '4', '5', '6', '7'}
    torch.set_num_threads(8)
    reports = {}
    for name, expected in EXPECTED.items():
        start = time.monotonic()
        folder = ROOT / name
        manifest = json.loads((folder / 'download_manifest.json').read_text())
        assert manifest['status'] == 'FILES_SHA256_VERIFIED'
        config = json.loads((folder / 'config.json').read_text())
        assert (config['model_type'], config['num_hidden_layers'], config['hidden_size']) == expected
        index = json.loads((folder / 'model.safetensors.index.json').read_text())
        keys, dtypes, numel = set(), set(), 0
        for shard in sorted(set(index['weight_map'].values())):
            with safe_open(folder / shard, framework='pt', device='cpu') as f:
                for key in f.keys():
                    assert key not in keys and index['weight_map'][key] == shard
                    keys.add(key)
                    tensor = f.get_slice(key)
                    dtypes.add(tensor.get_dtype())
                    numel += math.prod(tensor.get_shape())
        assert keys == set(index['weight_map'])
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        assert tokenizer.chat_template
        model, info = AutoModelForCausalLM.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16, attn_implementation='eager',
            device_map='cuda:0', output_loading_info=True)
        assert not info.get('missing_keys') and not info.get('unexpected_keys') and not info.get('mismatched_keys'), info
        info = {key: sorted(value) if isinstance(value, set) else value for key, value in info.items()}
        model.eval()
        prompt = 'What is 2 + 2? Reply with just the number.'
        tokens = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
            tokenize=True, add_generation_prompt=True, return_tensors='pt', return_dict=True).to('cuda:0')
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            generated = model.generate(**tokens, do_sample=False, max_new_tokens=24,
                                       pad_token_id=tokenizer.eos_token_id)
        output_ids = generated[0, tokens['input_ids'].shape[-1]:].tolist()
        response = tokenizer.decode(output_ids, skip_special_tokens=True)
        assert output_ids and response.strip()
        reports[name] = dict(status='OFFLINE_LOAD_AND_GENERATION_PASS', path=str(folder),
            source_repository=manifest['repository'], model_type=expected[0], layers=expected[1],
            hidden_size=expected[2], stored_parameter_elements=numel,
            weight_dtypes=sorted(dtypes), weight_shards=len(set(index['weight_map'].values())),
            downloaded_bytes=sum(x['Size'] for x in manifest['files']),
            prompt=prompt, response=response, generated_token_ids=output_ids,
            peak_cuda_bytes=torch.cuda.max_memory_allocated(), loading_info=info,
            seconds=round(time.monotonic()-start, 2))
        (folder / 'verification.json').write_text(json.dumps(reports[name], indent=2)+'\n')
        print(json.dumps(reports[name]), flush=True)
        del model, tokens, generated, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    summary = dict(status='ALL_MODELS_READY', torch=torch.__version__, transformers=transformers.__version__,
                   cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'], models=reports)
    (ROOT / 'verification_summary.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    main()
