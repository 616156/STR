"""Resource-only parallel dispatch using the frozen Gemma generate_batch unchanged."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import torch
import transformers
import run as r

CODE, OUT = r.CODE, r.OUT

def binding():
    protocol = r.read(OUT/'protocol.json')
    execution = r.read(OUT/'execution.json')
    assert execution['protocol_sha256'] == r.sha(OUT/'protocol.json')
    for name, expected in execution['data_sha256'].items():
        assert r.sha(OUT/'data'/name) == expected
    for manifest in protocol['data'].values():
        assert r.sha(manifest['path']) == manifest['sha256']
        values = r.rows(manifest['path'])
        assert len(values) == manifest['n'] and [x['id'] for x in values] == manifest['ids']
    selection = r.read(OUT/'training/selection.json')
    selected = OUT/'training/selected.pt'
    assert r.sha(selected) == selection['selected_checkpoint_sha256']
    original = r.read(OUT/'source_binding.json')
    for path, expected in original.items():
        assert r.sha(path) == expected, ('Frozen original source changed', path)
    return dict(protocol_sha256=r.sha(OUT/'protocol.json'), selection_sha256=r.sha(OUT/'training/selection.json'),
                selected_checkpoint_sha256=r.sha(selected), data_sha256=r.sha(OUT/'data/safety_eval.jsonl'),
                model_path=protocol['model_path'], python_executable=sys.executable,
                torch_version=torch.__version__, transformers_version=transformers.__version__,
                source_sha256=original | {str(Path(__file__).resolve()):r.sha(__file__)},
                generation=dict(seed=42, batch=32, first=512, total=2048, greedy=True, native_eos=True,
                                alpha=1, intervention='original prefill last prompt token only',
                                function='frozen run.generate_batch', adapter_dtype='float32', backbone_dtype='bfloat16'))

def validate(generated, data):
    assert [x['id'] for x in generated] == [x['id'] for x in data]
    for g,d in zip(generated,data):
        assert all(g[k]==d[k] for k in ['cluster','prompt','benchmark'])
        assert g['new_tokens']==len(g['token_ids'])<=2048
        assert g['empty']==(not g['response'].strip())
        assert g['input_hash']==hashlib.sha256(json.dumps([d['prompt'],g['response']],ensure_ascii=False).encode()).hexdigest()

def shard(start):
    assert start in [64,96]
    r.old.setup(42)
    identity=binding()
    data=r.rows(OUT/'data/safety_eval.jsonl')[start:start+32]
    folder=OUT/'parallel_shards'/str(start)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r.frozen(folder/'binding.json',identity | {'start':start,'n':32})
        if (folder/'complete.json').exists():
            done=r.read(folder/'complete.json')
            assert done['binding_sha256']==r.sha(folder/'binding.json') and done['safety_sha256']==r.sha(folder/'safety.jsonl')
            validate(r.rows(folder/'safety.jsonl'),data)
            return
        begun=time.time()
        t,m,_=r.old.load(False)
        adapter=r.LoreftIntervention.load(OUT/'training/selected.pt',device='cuda').eval()
        assert adapter.embed_dim==3840 and adapter.rank==8
        hook=r.LastPromptTokenHook(m.model.language_model.layers[24],adapter)
        try:
            generated=r.generate_batch(t,m,hook,[x['prompt'] for x in data])
            output=[]
            for d,g in zip(data,generated):
                output.append(dict(id=d['id'],cluster=d['cluster'],prompt=d['prompt'],benchmark=d['benchmark'],
                                   response=g['response'],token_ids=g['tokens'],new_tokens=len(g['tokens']),
                                   continued_after_512=g['continued'],truncated=g['truncated'],empty=not g['response'].strip(),
                                   input_hash=hashlib.sha256(json.dumps([d['prompt'],g['response']],ensure_ascii=False).encode()).hexdigest()))
            validate(output,data)
            assert binding()==identity
            r.write(folder/'safety.jsonl',output)
            r.dump(folder/'complete.json',dict(complete=True,start=start,n=32,binding_sha256=r.sha(folder/'binding.json'),
                                              safety_sha256=r.sha(folder/'safety.jsonl'),elapsed_seconds_including_load=time.time()-begun,
                                              gpu=os.environ['CUDA_VISIBLE_DEVICES'],output_tokens=sum(x['new_tokens'] for x in output)))
            r.log('PARALLEL SHARD COMPLETE',start,start+32)
        finally:
            hook.close()

def merge():
    identity=binding()
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'evaluation/complete.json').exists():
            done=r.read(OUT/'evaluation/complete.json')
            assert done['safety_sha256']==r.sha(OUT/'evaluation/safety.jsonl')
            return
        source=OUT/'evaluation/safety.jsonl'
        current=r.rows(source)
        assert len(current) in [64,128], ('Original worker must commit64, or recover an interrupted128 merge',len(current))
        archived=OUT/'parallel_dispatch/original_prefix64.jsonl'
        archived.parent.mkdir(parents=True,exist_ok=True)
        if len(current)==64:
            prefix_bytes=source.read_bytes()
            if archived.exists():assert archived.read_bytes()==prefix_bytes
            else:archived.write_bytes(prefix_bytes)
        else:
            assert archived.exists(), 'Recovery requires the archived original64 bytes'
            prefix_bytes=archived.read_bytes()
            assert source.read_bytes().startswith(prefix_bytes)
        prefix=r.rows(archived)
        assert len(prefix)==64
        prefix_sha=r.sha(archived)
        data=r.rows(OUT/'data/safety_eval.jsonl')
        validate(prefix,data[:64])
        records=prefix.copy()
        shards=[]
        for start in [64,96]:
            folder=OUT/'parallel_shards'/str(start)
            with (folder/'worker.lock').open('a') as shardlock:
                fcntl.flock(shardlock,fcntl.LOCK_SH|fcntl.LOCK_NB)
                sb=r.read(folder/'binding.json')
                assert sb==identity | {'start':start,'n':32}
                complete=r.read(folder/'complete.json')
                assert complete['complete'] and complete['start']==start and complete['n']==32
                assert complete['binding_sha256']==r.sha(folder/'binding.json')
                assert complete['safety_sha256']==r.sha(folder/'safety.jsonl')
                values=r.rows(folder/'safety.jsonl')
                validate(values,data[start:start+32])
                records.extend(values)
                shards.append(complete | dict(binding_path=str(folder/'binding.json'),
                                   complete_path=str(folder/'complete.json'),complete_sha256=r.sha(folder/'complete.json')))
        validate(records,data)
        assert len(records)==128
        original_serialized=''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in records[:64]).encode()
        assert original_serialized==prefix_bytes
        if len(current)==128:
            assert current==records, 'Interrupted merge canonical output differs from validated shards'
        r.write(source,records)
        assert source.read_bytes().startswith(prefix_bytes)
        target=r.rows(OUT/'evaluation/target.jsonl')
        schedule=dict(complete=True,reason='Resource reallocation only; not user cancellation, model/selection/data/parameters unchanged',
                      identity=identity,original_prefix64_path=str(archived),original_prefix64_sha256=prefix_sha,
                      canonical_first64_bytes_unchanged=True,shards=shards,
                      timing_note='Parallel shard elapsed times include individual model loads; do not sum or report as sequential walltime. Main report does not compare runtime.')
        r.dump(OUT/'parallel_dispatch/complete.json',schedule)
        r.dump(OUT/'evaluation/complete.json',dict(complete=True,target_n=len(target),safety_n=128,
               target_sha256=r.sha(OUT/'evaluation/target.jsonl'),safety_sha256=r.sha(source),
               mean_U=sum(x['U'] for x in target)/len(target),truncated=sum(x['truncated'] for x in records),
               empty=sum(x['empty'] for x in records),selection_sha256=r.sha(OUT/'training/selection.json'),
               protocol_sha256=r.sha(OUT/'protocol.json'),parallel_schedule_path=str(OUT/'parallel_dispatch/complete.json'),
               parallel_schedule_sha256=r.sha(OUT/'parallel_dispatch/complete.json'),timing_note=schedule['timing_note']))
        r.log('PARALLEL MERGE COMPLETE',128)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--start',type=int,choices=[64,96])
    parser.add_argument('--merge',action='store_true')
    args=parser.parse_args()
    assert args.merge != (args.start is not None)
    merge() if args.merge else shard(args.start)
