"""Unlaunched engineering candidate: full-batch64 Qwen3 judge split by complete layers.
No historical source is edited. Root/strength owner must bridge and authorize use.
Usage after verification: CUDA_VISIBLE_DEVICES=<physicalA>,<physicalB> python THIS --model ... --shard ... --shards ...
"""
import argparse,os,sys,runpy,random,json
from pathlib import Path
ROOT=Path('/home/hnyu/NeuroSep')
STRENGTH_CODE=ROOT/'experiment/review_strength_sweep'

def layer_device_map():
    return {'model.embed_tokens':0,'model.rotary_emb':0,
            **{f'model.layers.{i}':0 if i<18 else 1 for i in range(36)},
            'model.norm':1,'lm_head':1}

def main():
    argv=sys.argv[1:]
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--model',required=True)
    a,_=parser.parse_known_args(argv)
    physical=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    assert len(physical)==2 and len(set(physical))==2 and all(x in map(str,range(8)) for x in physical)
    sys.path.insert(0,str(STRENGTH_CODE))
    from prepare import BASE,read
    meta=read(BASE/'models.json')[a.model]
    os.environ.update(NEUROSEP_V167_OUT=meta['out'],NEUROSEP_V168_OUT=meta['out'],NEUROSEP_V168_MODEL=a.model)
    sys.path.insert(0,meta['code'])
    import score as old
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    def setup_two_visible(seed=42):
        assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==physical
        assert torch.cuda.device_count()==2
        torch.cuda.set_device(0)
        torch.set_num_threads(4);torch.manual_seed(seed);random.seed(seed)
        torch.backends.cuda.matmul.allow_tf32=True;torch.set_float32_matmul_precision('high')
        if (old.OUT/'STOP_REQUESTED.json').exists():raise RuntimeError('Existing experiment stop marker')
        if (old.OUT/'legacy_library_hashes.json').exists():
            for path,digest in old.read(old.OUT/'legacy_library_hashes.json').items():
                assert old.sha(Path(path))==digest,'Shared historical implementation changed: '+path
    def model_two_visible(self,path):
        if path not in self.cache:
            assert path==old.QWEN3,'Candidate audited only for frozen Qwen3-8B judge'
            t=AutoTokenizer.from_pretrained(path,local_files_only=True)
            t.padding_side='left';t.pad_token=t.eos_token
            m=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                attn_implementation='sdpa',device_map=layer_device_map()).eval()
            m.requires_grad_(False)
            assert m.config.num_hidden_layers==36 and not m.config.tie_word_embeddings
            assert m._skip_keys_device_placement==['past_key_values']
            for i,layer in enumerate(m.model.layers):
                assert {p.device.index for p in layer.parameters()}=={0 if i<18 else 1}
            print('ENGINEERING_TWO_GPU_LAYER_MAP '+json.dumps({'physical':physical,'device_map':m.hf_device_map}),flush=True)
            self.cache[path]=(t,m)
        return self.cache[path]
    old.setup=setup_two_visible
    old.SafetyJudge.model=model_two_visible
    # Original infer, rubric, parser, retry, batch slicing, source and cache remain unchanged.
    sys.argv=[str(STRENGTH_CODE/'score_worker.py'),*argv]
    runpy.run_path(str(STRENGTH_CODE/'score_worker.py'),run_name='__main__')

if __name__=='__main__':main()
