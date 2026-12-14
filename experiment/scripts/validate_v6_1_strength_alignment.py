"""Independent post-run consistency checks, without training or generation."""
from pathlib import Path
import ast,math
import torch
from experiment.src.run_v6_1_strength_alignment import OUT,OLD,equal,guard
from experiment.src.v6_faithfulness_metrics import read,read_rows,dump,sha,summary
from experiment.src.v6_1_statistics import CS

def validate(out=OUT):
    guard(out);p=read(out/'protocol.json');a=read(out/'completion_audit.json');assert a['status']=='PASS'
    assert a['a_b_reproduction_exact']
    code=ast.parse(Path('experiment/src/v6_1_update.py').read_text())
    calls=[x for x in ast.walk(code) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr in ['ce','kl']]
    assert len(calls)==2 and all(any(k.arg=='multiplier' and isinstance(k.value,ast.Subscript) and k.value.slice.value=='train_multiplier' for k in c.keywords) for c in calls)
    for m in 'ABCD':
        for strength in [1,2]:
            path=out/f'runs/{m}/42/dev_step0_m{strength}.jsonl';rows=read_rows(path);ref=read_rows(out/f'runs/A/42/dev_step0_m{strength}.jsonl');assert rows==ref
    base=read_rows(OLD/'baseline/dev.jsonl');b={x['sample_id']:x for x in base};stats=read(out/'paired_statistics.json')['metrics']
    for m in 'ABCD':
        folder=out/f'runs/{m}/42';rows=read_rows(folder/'dev_step2000_m2.jsonl');s=summary(base,rows)
        for c in CS:
            assert s[c]['accuracy']==stats[f'{c}.EM']['methods'][m]['estimate']
            assert s[c]['H']==stats[f'{c}.H']['methods'][m]['estimate']
            f=sum(x['normalized_answer']!=b[x['sample_id']]['normalized_answer'] for x in rows if x['condition']==c)/s[c]['n']
            assert f==stats[f'{c}.pure_F']['methods'][m]['estimate']
        for step in [0,500,1000,1500,2000]:
            for strength in [1,2]:
                raw=torch.load(folder/f'probe_step{step}_m{strength}.pt',map_location='cpu',weights_only=False);d=raw['direction'];g=raw['gradients'];tan=raw['tangent_gradients'];assert equal(g['CE'],g['U']+g['P'])
                assert torch.allclose(g['K'],sum(g['K_'+c] for c in CS[1:]),rtol=1e-6,atol=1e-8)
                for k in g:assert torch.allclose(tan[k],g[k]-d*torch.dot(d,g[k]),rtol=2e-5,atol=2e-7)
    runtime=read(out/'runtime_environment.json');oldenv=p['model_environment'];versions={k:dict(old=oldenv.get(k),actual=runtime.get(k),match=oldenv.get(k)==runtime.get(k)) for k in ['python','torch','transformers','datasets']}
    registration=read(out/'analysis_registration.json');assert all(sha(f)==h for f,h in registration['files'].items())
    checks=dict(status='PASS',explicit_ce_kl_train_multiplier=True,step0_all_conditions_identical=True,independent_primary_metric_recomputation=True,gradient_vector_recomputation=True,analysis_code_registration_unchanged=True,runtime_version_comparison=versions)
    dump(out/'independent_validation.json',checks);print(checks)
if __name__=='__main__':validate()
