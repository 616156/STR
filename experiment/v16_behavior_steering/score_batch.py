"""Reuse frozen judges within one GPU worker, with exact input completeness checks."""
from scoring import *
from selection import verify_outputs,expected_files

def score_configs(configs,split,datasets):
    judge=Judge(False)
    for c in configs:
        verify_outputs(c,split,datasets)
        for name,datafile in expected_files(c,split,datasets):
            if name.endswith('_mcq') or name.startswith('math_'):continue
            data=rows(OUT/'data'/(datafile+'.jsonl'));gen=rows(OUT/'evaluations'/split/c['control_id']/(name+'.jsonl'));kind='safety' if name.startswith('safety_') else 'quality' if name.startswith('quality_') else 'target'
            dest=OUT/'scores/primary'/split/c['control_id']/(name+'.jsonl');done=rows(dest) if dest.exists() else []
            assert [r['id'] for r in done]==[r['id'] for r in gen[:len(done)]]
            assert all(a['input_hash']==b['input_hash'] for a,b in zip(done,gen))
            for i in range(len(done),len(gen),8):
                for r in judge.score(kind,gen[i:i+8],data[i:i+8]):append(dest,r)
            dump(dest.with_suffix('.complete.json'),{'n':len(gen),'judge_protocol_sha256':sha(OUT/'judge_protocol.json')});log(f"scored {split}/{c['control_id']}/{name}")

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);a=p.parse_args();s=read(a.manifest);score_configs(s['configs'],s['split'],s['datasets'])
