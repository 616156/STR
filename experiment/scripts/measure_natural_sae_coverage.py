"""Observe natural activations on validation strong-prompt baseline trajectories."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from src.data import MCQSample
from src.sae_data import prompt
from src.sae_adapter import SAERunner
from src.rank_sae_features import dump

p=argparse.ArgumentParser();p.add_argument('run_dir');a=p.parse_args();out=Path(a.run_dir)
cfg=json.loads((out/'config_resolved.json').read_text())['config'];plan=json.loads((out/'ablation_plan.json').read_text())
result={}
if plan['features']:
    torch.set_num_threads(8);torch.manual_seed(cfg['seed']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    raw=json.loads((out/'data_splits.json').read_text())['validation']
    samples=[MCQSample(r['id'],r['question'],r['choices'],r['gold_answer'],r['domain']) for r in raw]
    base={r['sample_id']:r for r in map(json.loads,(out/'generations.jsonl').read_text().splitlines()) if r['split']=='validation' and r['method']=='strong_prompt'}
    runner=SAERunner(cfg);logs=[]
    for j in plan['features']:
        rows=[];bs=cfg['generation']['batch_size']
        for offset in range(0,len(samples),bs):
            batch=samples[offset:offset+bs]
            obs=runner.generate_records([prompt(s,'strong',cfg) for s in batch],dict(feature=j,alpha=0.,scale=1.,position='prompt_and_generation',mode='observe'))
            for s,r in zip(batch,obs):
                assert r['raw_generated_token_ids']==base[s.id]['raw_generated_token_ids']
                rows.append(r);logs.append(dict(sample_id=s.id,feature=j,**r))
        positive=sum(r['ablation_positive_positions'] for r in rows);n=sum(r['ablation_positions'] for r in rows)
        result[str(j)]=dict(positive_positions=positive,positions=n,coverage=positive/n,baseline_tokens_identical=True)
    (out/'natural_coverage_generations.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in logs))
dump(out/'natural_ablation_coverage.json',result);print(result)
