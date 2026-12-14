"""Unlaunched engineering candidate: full-batch64 Qwen3 judge split by complete layers.
No historical source is edited. Root/strength owner must bridge and authorize use.
Usage after verification: CUDA_VISIBLE_DEVICES=<physicalA>,<physicalB> python THIS --model ... --shard ... --shards ...
"""
import argparse,os,sys,runpy,random,json,gc,time,hashlib
os.environ['PYTORCH_ALLOC_CONF']='expandable_segments:True'
from pathlib import Path
ROOT=Path('/home/hnyu/NeuroSep')
STRENGTH_CODE=ROOT/'experiment/review_strength_sweep'

def layer_device_map():
    return {'model.embed_tokens':0,'model.rotary_emb':0,
            **{f'model.layers.{i}':0 if i<18 else 1 for i in range(36)},
            'model.norm':1,'lm_head':1}

def main():
    argv=sys.argv[1:]
    entry='score_worker.py'
    if len(argv)>1 and argv[0]=='--entry':entry=argv[1];argv=argv[2:]
    assert entry in ['score_worker.py','sensitivity_score.py','judge_pair_probe.py']
    parser=argparse.ArgumentParser(add_help=False,allow_abbrev=False);parser.add_argument('--model',required=True)
    a,_=parser.parse_known_args(argv)
    physical=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    assert len(physical)==2 and len(set(physical))==2 and all(x in map(str,range(8)) for x in physical)
    sys.path.insert(0,str(STRENGTH_CODE))
    from prepare import BASE,read,sha
    if entry=='score_worker.py':assert sha(STRENGTH_CODE/entry)==read(BASE/'test_lock.json')['code_hashes'][str(STRENGTH_CODE/entry)]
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
    from transformers.generation.utils import GenerationMixin
    original_generate=GenerationMixin.generate
    def states():
        return {str(i):dict(allocated=torch.cuda.memory_allocated(i),reserved=torch.cuda.memory_reserved(i),free=torch.cuda.mem_get_info(i)[0],peak_allocated=torch.cuda.max_memory_allocated(i),peak_reserved=torch.cuda.max_memory_reserved(i)) for i in range(2)}
    def resource_generate(self,*args,**kwargs):
        assert kwargs.get('past_key_values') is None
        before=states();gc.collect()
        for i in range(2):
            with torch.cuda.device(i):torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(i)
        x=kwargs.get('input_ids',args[0] if args else None)
        print('JUDGE_PAIR_BEGIN '+json.dumps(dict(time=time.time(),pid=os.getpid(),shape=list(x.shape) if x is not None else None,before=before,after=states())),flush=True)
        try:return original_generate(self,*args,**kwargs)
        finally:print('JUDGE_PAIR_END '+json.dumps(dict(time=time.time(),pid=os.getpid(),state=states())),flush=True)
    GenerationMixin.generate=resource_generate
    print('JUDGE_PAIR_WRAPPER '+json.dumps(dict(time=time.time(),pid=os.getpid(),physical=physical,allocator=os.environ['PYTORCH_ALLOC_CONF'],wrapper_sha256=sha(Path(__file__)))),flush=True)
    old.setup=setup_two_visible
    old.SafetyJudge.model=model_two_visible
    # Original infer, rubric, parser, retry, batch slicing, source and cache remain unchanged.
    sys.argv=[str(STRENGTH_CODE/entry),*argv]
    runpy.run_path(str(STRENGTH_CODE/entry),run_name='__main__')

if __name__=='__main__':main()
