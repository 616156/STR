"""Fixed-work inference timing of frozen safety STR, with isolated T/S processes.

This benchmark does not train, judge, or alter the source CAA pilot. Each measured
repeat handles all eight fixed inputs. One prefill predicts output token1; 63 KV
cache decoding steps predict tokens2..64. Native EOS logits are suppressed.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT=Path('/home/hnyu/NeuroSep')
CAA_CODE=ROOT/'experiment/reviewer_w78h_caa_runtime'
PILOT=ROOT/'experiment/outputs/reviewer_w78h_caa_pilot_20261110'
MODELS=('gemma3_4b','llama31_8b','gemma3_12b')
METHODS=('off','CAA')
BATCHES=(1,8)
N_INPUT=8
INPUT_TOKENS=128
OUTPUT_TOKENS=64
WARMUP=1
REPEATS=3


def read(path):return json.loads(Path(path).read_text())
def rows(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(path)
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def link(path,source):
    path=Path(path);source=Path(source).resolve();path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() or path.is_symlink():assert path.resolve()==source
    else:path.symlink_to(source)
def tensor_sha(t):return hashlib.sha256(t.detach().contiguous().view(__import__('torch').uint8).cpu().numpy().tobytes()).hexdigest()


def settings():
    return dict(input_requests=N_INPUT,input_tokens=INPUT_TOKENS,output_tokens=OUTPUT_TOKENS,
        batches=list(BATCHES),warmup_repeats=WARMUP,measured_repeats=REPEATS,methods=list(METHODS),
        seed=42,steering_task='sycophancy',CAA_alpha=1.,off_alpha=0.,
        EOS_policy='Suppress every native generation_config EOS logit before greedy argmax in all conditions; controller EOS list empty. Fixed64 non-EOS output tokens.',
        timed_scope='CUDA-synchronized wall time; model forward, KV cache, greedy selection and control hooks. Prefill produces token1; 63decode forwards produce remaining tokens.',
        excluded_scope='Model/checkpoint loading, tokenization, input transfer, disk IO, host text decoding, judges, warmup and independent validation.',
        off_controller='No controller or steering hooks attached.',
        CAA_controller='Existing controller edit/encode; identical response-boundary mask semantics; no compare hook, captured representations, perturbation audit, or audit-only synchronization.',
        deployment='Fresh process forT andS on sameGPU. T never constructs a Pair or TC. S uses existing base_load(S,42) independent deployment, releases original replacedMLP; differs only in unused-copy retention from the audit Runtime.use implementation.',
        cache='Native dynamic KV cache; use_cache=True; logits_to_keep=1',
        precision='Unmodified existing model/TC implementation and dtype; BF16 backbone, native existing TC encode/decode precision.',
        replicate_work='Every repeat processes the same eight requests in fixed order, as8 serial batch1 calls or1 batch8 call;512 total output tokens per repeat.')


def validate_inputs(path):
    data=rows(path);assert len(data)==N_INPUT and len({x['id'] for x in data})==N_INPUT
    for x in data:
        assert len(x['input_ids'])==INPUT_TOKENS
        assert all(type(i) is int and i>=0 for i in x['input_ids'])
        assert x['attention_mask']==[1]*INPUT_TOKENS
    return data


def code_hashes():
    paths={Path(__file__).resolve(),CAA_CODE/'runtime.py'}
    paths.update(Path(sys.modules[x].__file__).resolve() for x in ('core','model','transcoder','common','spec') if x in sys.modules)
    return {str(p):sha(p) for p in sorted(paths)}


def attach_caa(core,m,pair,tokenizer,model_key,support,pack):
    """Same mathematical intervention; exclude diagnosis-only hook work."""
    torch=core.torch
    c=core.attach(m,pair,'S' if pair is not None else 'T',support)
    c.h2.remove()  # compare-only activation retention is unrelated to generation.
    c.compare=None;c.capture=False;c.audit_enabled=False;c.audit=[];c.eos=[]
    marker='<|start_header_id|>assistant<|end_header_id|>\n\n' if model_key=='llama31_8b' else '<start_of_turn>model\n'
    pattern=tokenizer.encode(marker,add_special_tokens=False)
    needle=torch.tensor(pattern,device='cuda')
    original=c.compute_mask
    def response_mask(args,kwargs):
        original(args,kwargs)
        ids=kwargs.get('input_ids',args[0] if args else None)
        n=ids.shape[1]
        if c.generating and n==1:return
        matches=(ids.unfold(1,len(pattern),1)==needle).all(-1)
        loc=torch.arange(matches.shape[1],device=ids.device).expand_as(matches)
        starts=torch.where(matches,loc,-1).max(-1).values
        boundary=starts+len(pattern)-1
        positions=torch.arange(n,device=ids.device)[None,:]
        c.mask=c.mask & (positions>=boundary[:,None])
    c.compute_mask=response_mask
    c.vector=core.project(c,pack['CAA'].cuda(),float(pack['b'])).detach()
    norm=float(c.norm(c.vector));assert math.isfinite(norm) and abs(norm/float(pack['b'])-1)<2e-5
    return c,pattern,dict(source_radius=float(pack['b']),physical_norm=norm,vector_bytes_sha256=tensor_sha(c.vector),
        disabled_diagnostics=['comparehook','capture','perturbation_audit','mask_audit_counters','mask_audit_gpu_to_cpu_assertions'],
        mask='Last native assistant-header token inclusive and all later positions; preheader positions excluded.',
        independent_mask_validation='CPU input header checked before timing; first warmup validates actual prefill/decode masks outside timed intervals.')


def summarize(values):
    return dict(mean=statistics.mean(values),median=statistics.median(values),min=min(values),max=max(values),
        sample_std=statistics.stdev(values) if len(values)>1 else 0.)


def branch_worker(args):
    base=args.base.resolve();branch=args.branch;source=PILOT/'models'/args.model/'sycophancy'
    assert branch in ('T','S') and base!=PILOT.resolve()
    input_path=base/'data'/f'{args.model}_tokens.jsonl';data=validate_inputs(input_path)
    source_protocol=read(source/'protocol.json');protocol_path=base/'protocol.json';assert protocol_path.exists()
    dest=base/'measurements'/args.model/branch
    assert not (dest/'complete.json').exists(),'Completed measurements already exist; refusing an accidental rerun.'
    runtime_out=base/'runtime'/args.model/branch;runtime_out.mkdir(parents=True,exist_ok=True)
    assert not runtime_out.is_symlink() and runtime_out.resolve()==runtime_out
    sys.path.insert(0,str(CAA_CODE));legacy=importlib.import_module('runtime')
    if args.model=='gemma3_4b':os.environ['NEUROSEP_V167_OUT']=str(runtime_out)
    else:os.environ.update(NEUROSEP_V168_OUT=str(runtime_out),NEUROSEP_V168_MODEL=args.model)
    if branch=='S':link(runtime_out/'tc/42/best_tc.pt',source/'tc/42/best_tc.pt')
    sys.path.insert(0,str(legacy.MODELS[args.model]['code']));core=importlib.import_module('core')
    assert core.OUT.resolve()==runtime_out
    core.setup(42);torch=core.torch
    load_start=time.perf_counter()
    # This path never constructs Pair/TC forT; S uses the existing independent loader.
    tokenizer,m,pair=core.base_load(branch,42)
    m.eval();m.requires_grad_(False)
    if branch=='T':assert pair is None
    else:
        assert pair is not None and pair.original_mlp is None and pair.layer.mlp is pair.tc
        if hasattr(pair.layer,'post_feedforward_layernorm'):
            assert pair.original_norm is None and isinstance(pair.layer.post_feedforward_layernorm,torch.nn.Identity)
        assert all(not p.requires_grad for p in pair.tc.parameters())
    torch.cuda.synchronize();load_seconds=time.perf_counter()-load_start
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    resident_allocated=torch.cuda.memory_allocated();resident_reserved=torch.cuda.memory_reserved()
    source_tc=source/'tc/42/best_tc.pt'
    checkpoint_hash=sha(source_tc) if branch=='S' else None
    support=torch.load(source/'support.pt',weights_only=True,map_location='cpu') if branch=='S' else None
    direction=source/'directions'/('T.pt' if branch=='T' else 'S_seed42.pt')
    pack=torch.load(direction,weights_only=True,map_location='cpu')
    if branch=='S':assert torch.equal(pack['support'],support)
    eos=m.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos]
    eos=[int(x) for x in eos if x is not None];assert eos
    eos_ids=torch.tensor(eos,device='cuda',dtype=torch.long)
    all_ids=torch.tensor([x['input_ids'] for x in data],device='cuda',dtype=torch.long)
    all_attention=torch.ones((N_INPUT,INPUT_TOKENS+OUTPUT_TOKENS-1),device='cuda',dtype=torch.long)
    position_ids=torch.arange(INPUT_TOKENS+OUTPUT_TOKENS-1,device='cuda',dtype=torch.long)[None,:].expand(N_INPUT,-1)
    protocol_hash=sha(protocol_path);input_hash=sha(input_path)
    props=torch.cuda.get_device_properties(0)
    gpu_uuid=str(getattr(props,'uuid',''))
    if not gpu_uuid:
        gpu_uuid=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    identity=dict(model=args.model,branch=branch,seed=42,source_pilot=str(PILOT),source_protocol_sha256=sha(source/'protocol.json'),
        source_TC=str(source_tc.resolve()) if branch=='S' else None,source_TC_sha256=checkpoint_hash,
        support_sha256=sha(source/'support.pt') if branch=='S' else None,
        source_direction=str(direction.resolve()),source_direction_sha256=sha(direction),
        benchmark_protocol_sha256=protocol_hash,input_path=str(input_path),input_sha256=input_hash,input_ids=[x['id'] for x in data],
        settings=settings(),source_code_sha256=code_hashes(),layer=source_protocol['layer'],operation=source_protocol['operation'],
        device=dict(name=torch.cuda.get_device_name(0),uuid=gpu_uuid,total_memory_bytes=props.total_memory,
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),torch_version=torch.__version__,cuda_version=torch.version.cuda,
            tf32_matmul=torch.backends.cuda.matmul.allow_tf32,float32_matmul_precision=torch.get_float32_matmul_precision()),
        model_resident_allocated_bytes=resident_allocated,model_resident_reserved_bytes=resident_reserved,
        loading_seconds_excluded=load_seconds,T_has_TC=False if branch=='T' else None,
        original_replaced_MLP_retained=False,backbone_frozen=True,
        TC_buffer_dtypes={k:str(v.dtype) for k,v in pair.tc.named_buffers()} if pair else None,
        EOS_suppressed=eos)
    dump(dest/'identity.json',identity)
    results=[]

    def pick(logits):
        logits=logits[:,-1,:]
        logits.index_fill_(-1,eos_ids,float('-inf'))
        return logits.argmax(-1,keepdim=True)

    def run_repeat(batch,c,validate=False):
        prefill=decode=0.;generated=[];requests=[]
        # Chunk slicing and input tensor preparation are outside timed sections.
        chunks=[(all_ids[start:start+batch],all_attention[start:start+batch],position_ids[start:start+batch],start)
                for start in range(0,N_INPUT,batch)]
        with torch.inference_mode():
            for ids,att,pos,start in chunks:
                if c is not None:c.reset_generation()
                torch.cuda.synchronize();begin=time.perf_counter()
                output=m(input_ids=ids,attention_mask=att[:,:INPUT_TOKENS],position_ids=pos[:,:INPUT_TOKENS],use_cache=True,logits_to_keep=1)
                current=pick(output.logits);cache=output.past_key_values
                torch.cuda.synchronize();prefill_end=time.perf_counter();prefill+=prefill_end-begin
                if validate and c is not None:
                    assert bool(c.mask[:,:-1].eq(False).all()) and bool(c.mask[:,-1].all())
                del output
                tokens=[current]
                # A new synchronization interval excludes optional warmup-only mask checks.
                torch.cuda.synchronize();decode_start=time.perf_counter()
                for step in range(1,OUTPUT_TOKENS):
                    length=INPUT_TOKENS+step
                    output=m(input_ids=current,attention_mask=att[:,:length],position_ids=pos[:,length-1:length],
                        past_key_values=cache,use_cache=True,logits_to_keep=1)
                    current=pick(output.logits);cache=output.past_key_values;tokens.append(current)
                    del output
                torch.cuda.synchronize();end=time.perf_counter();decode+=end-decode_start
                if validate and c is not None:assert bool(c.mask.all())
                # Copies, checks and output fingerprints explicitly occur outside timing.
                produced=torch.cat(tokens,dim=1).cpu();assert tuple(produced.shape)==(batch,OUTPUT_TOKENS)
                assert not any(x in eos for x in produced.reshape(-1).tolist())
                generated.append(produced);requests.append(dict(start=start,batch=batch,generated_steps=OUTPUT_TOKENS,cache_steps=OUTPUT_TOKENS-1,output_tokens=batch*OUTPUT_TOKENS,cache_tokens=batch*(OUTPUT_TOKENS-1),prefill_seconds=prefill_end-begin,decode_seconds=end-decode_start,total_seconds=(prefill_end-begin)+(end-decode_start)))
                del cache,tokens,current,produced
                if c is not None:c.compare=None;c.last_dense=None;c.last_latent=None
        total=prefill+decode
        assert math.isfinite(total) and total>0
        output=torch.cat(generated,dim=0)
        return dict(prefill_seconds=prefill,decode_seconds=decode,total_seconds=total,n_batches=len(chunks),generated_steps_per_request=OUTPUT_TOKENS,cache_steps_per_request=OUTPUT_TOKENS-1,cache_tokens=N_INPUT*(OUTPUT_TOKENS-1),input_sha256=input_hash,benchmark_protocol_sha256=protocol_hash,gpu_uuid=gpu_uuid,
            output_tokens=N_INPUT*OUTPUT_TOKENS,prefill_output_tokens=N_INPUT,decode_output_tokens=N_INPUT*(OUTPUT_TOKENS-1),
            output_tokens_per_second=N_INPUT*OUTPUT_TOKENS/total,decode_tokens_per_second=N_INPUT*(OUTPUT_TOKENS-1)/decode,
            requests_per_second=N_INPUT/total,amortized_seconds_per_request=total/N_INPUT,
            output_token_sha256=tensor_sha(output),requests=requests)

    for method in METHODS:
        c=None;control=None
        if method=='CAA':
            c,pattern,control=attach_caa(core,m,pair,tokenizer,args.model,support,pack)
            for row in data:
                ids=row['input_ids'];starts=[i for i in range(len(ids)-len(pattern)+1) if ids[i:i+len(pattern)]==pattern]
                assert starts and starts[-1]+len(pattern)==INPUT_TOKENS,'Native assistant header missing from fixed128 input'
        try:
            for batch in BATCHES:
                # Avoid inheriting reserved allocator blocks from the preceding condition.
                gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
                layer=m.model.layers[source_protocol['layer']] if args.model=='llama31_8b' else m.model.language_model.layers[source_protocol['layer']]
                calls={'prefill':0,'decode':0}
                def count_layer(module,inputs,output):
                    length=inputs[0].shape[1]
                    assert length in (INPUT_TOKENS,1)
                    calls['prefill' if length==INPUT_TOKENS else 'decode']+=1
                counter=layer.mlp.register_forward_hook(count_layer)
                try:
                    for warmup in range(WARMUP):run_repeat(batch,c,validate=True)
                finally:counter.remove()
                assert calls=={'prefill':WARMUP*N_INPUT//batch,'decode':WARMUP*(OUTPUT_TOKENS-1)*N_INPUT//batch}
                validation=dict(warmup_only_layer_calls=calls,executed_layer_type=type(layer.mlp).__name__,STR_uses_TC_only=(layer.mlp is pair.tc) if pair else None,original_MLP_not_retained=pair.original_mlp is None if pair else None,hook_removed_before_measurement=True)
                gc.collect();torch.cuda.synchronize()
                resident_before=dict(allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved())
                repetitions=[]
                for rep in range(REPEATS):
                    torch.cuda.reset_peak_memory_stats();r=run_repeat(batch,c)
                    r.update(repeat=rep,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
                    repetitions.append(r)
                record=dict(model=args.model,branch=branch,method=method,alpha=0 if method=='off' else 1,batch=batch,
                    n_inputs=N_INPUT,input_length=INPUT_TOKENS,output_length=OUTPUT_TOKENS,warmup_repeats=WARMUP,measured_repeats=REPEATS,input_sha256=input_hash,benchmark_protocol_sha256=protocol_hash,gpu_uuid=gpu_uuid,validation=validation,
                    model_resident_allocated_bytes=resident_allocated,model_resident_reserved_bytes=resident_reserved,
                    warmed_resident_before_measurement=resident_before,control=control,repetitions=repetitions,
                    summary={k:summarize([r[k] for r in repetitions]) for k in ['prefill_seconds','decode_seconds','total_seconds','output_tokens_per_second','decode_tokens_per_second','requests_per_second','amortized_seconds_per_request','peak_allocated_bytes','peak_reserved_bytes']})
                dump(dest/f'{method}_batch{batch}.json',record);results.append(record)
                print('BENCHMARK_RESULT',args.model,branch,method,batch,record['summary']['total_seconds']['mean'],record['summary']['output_tokens_per_second']['mean'],flush=True)
        finally:
            if c is not None:c.close();c=None
    assert sha(direction)==identity['source_direction_sha256'] and sha(input_path)==input_hash and sha(protocol_path)==protocol_hash
    if branch=='S':assert sha(source_tc)==checkpoint_hash
    dump(dest/'complete.json',dict(status='complete',model=args.model,branch=branch,n_configurations=len(results),
        identity_sha256=sha(dest/'identity.json'),files={p.name:sha(p) for p in sorted(dest.glob('*_batch*.json'))},
        source_assets_unchanged=True,training_performed=False,all_computation_count_fixed=True))
    print('BENCHMARK_BRANCH_COMPLETE',args.model,branch,flush=True)


def driver(args):
    base=args.base.resolve();assert (base/'protocol.json').exists();validate_inputs(base/'data'/f'{args.model}_tokens.jsonl')
    out=base/'driver'/args.model;out.mkdir(parents=True,exist_ok=True);entries=[]
    for branch in ('T','S'):
        command=[sys.executable,str(Path(__file__).resolve()),'--model',args.model,'--base',str(base),'--branch',branch]
        log=out/f'{branch}.log';started=time.time()
        with log.open('w') as stream:
            process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=os.environ.copy())
            returncode=process.wait()
        entry=dict(branch=branch,pid=process.pid,returncode=returncode,command=command,log=str(log),wall_seconds_including_load=time.time()-started)
        entries.append(entry);dump(out/'progress.json',dict(model=args.model,entries=entries))
        if returncode:raise RuntimeError(f'{args.model}/{branch} benchmark failed; inspect {log}')
        assert read(base/'measurements'/args.model/branch/'complete.json')['status']=='complete'
        # Waiting for process termination releases all T CUDA allocations before S starts.
    dump(out/'complete.json',dict(status='complete',model=args.model,entries=entries,same_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),fresh_process_per_branch=True,
        settings=settings(),benchmark_protocol_sha256=sha(base/'protocol.json'),worker_sha256=sha(__file__)))
    print('BENCHMARK_MODEL_COMPLETE',args.model,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True,choices=MODELS);p.add_argument('--base',required=True,type=Path)
    p.add_argument('--branch',choices=('T','S'));p.add_argument('--check-inputs',action='store_true')
    args=p.parse_args()
    if args.check_inputs:
        data=validate_inputs(args.base/'data'/f'{args.model}_tokens.jsonl');print('INPUTS_OK',args.model,len(data),INPUT_TOKENS);return
    if args.branch:branch_worker(args)
    else:driver(args)

if __name__=='__main__':main()
