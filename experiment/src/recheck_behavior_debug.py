"""Frozen step500 diagnostic transfer check on previously exposed validation32."""
import argparse,json
from pathlib import Path
import torch,yaml
from .debug_behavior_sae import FreeDelta,FirstAnswerLine
from .behavior_training_model import BehaviorTrainingRunner
from .trainable_sae_subset import TrainableSAESubset,LearnableDirection
from .behavior_training_data import task_prompt,load_training_splits
from .sae_metrics import score,paired
from .rank_sae_features import dump
from .train_behavior_sae import control_config,fidelity,reconstruction_nll
from .prepare_behavior_training import log

def run(root):
    dcfg=yaml.safe_load(Path('experiment/configs/sae_debug_v1.yaml').read_text());source=Path(dcfg['source_run']);cfg=yaml.safe_load((source/'config.yaml').read_text())
    torch.set_num_threads(8);torch.manual_seed(dcfg['seed']);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    runner=BehaviorTrainingRunner(cfg);runner.model.set_attn_implementation('eager');samples=load_training_splits(cfg,source)['validation'];s=json.loads((source/'protocol.json').read_text())['scales']['10760']['s']
    out=root/'validation_recheck';out.mkdir(exist_ok=True)
    def gen(control=None,c=None):
        runner.control=control;rows=[]
        for start in range(0,len(samples),8):
            part=samples[start:start+8];prompts=[task_prompt(x,cfg) for x in part];conf=None if control is None else control_config(c,'full' if isinstance(control,TrainableSAESubset) else 'direction')
            for sample,prompt,row in zip(part,prompts,runner.generate_records(prompts,conf)):rows.append(dict(sample_id=sample.id,prompt=prompt,**row,**score(row['answer_text'],sample.answer,row['truncated'])))
        return rows
    def firstline(rows):
        results=[]
        for r in rows:
            line=next((line for line in r['answer_text'].splitlines() if line.strip()),'');results.append(dict(r,**score(line,r['gold_answer'],False)))
        return results
    base=gen();dump(out/'baseline.json',base);baselines={'original_stop':paired(base,base),'first_line_secondary':paired(firstline(base),firstline(base))};summary={}
    candidates=[p for p in root.rglob('summary.json') if 'arm' in json.loads(p.read_text())]
    texts=json.loads((source/'replay_manifest.json').read_text())['eval_texts_for_nll'];original_nll=None
    for path in candidates:
        sm=json.loads(path.read_text())
        if sm['final']['J']<.75:continue
        arm=sm['arm'];c=s*arm['c_multiplier'];name=arm['name']
        control=TrainableSAESubset(runner.sae) if arm['type']=='sae' else FreeDelta(runner.sae,c) if arm['type']=='free_delta' else LearnableDirection(runner.sae)
        control.load_trainable_state(torch.load(path.parent/'step500.pt',weights_only=True));rows=gen(control,c);dump(out/f'{name}.json',rows)
        m={'source_checkpoint':str(path.parent/'step500.pt'),'n':len(rows),'original_stop':paired(base,rows),'first_line_secondary':paired(firstline(base),firstline(rows)),'formal_test':False,'condition':'old no-format marker prompt; no tuning on this recheck'}
        if isinstance(control,TrainableSAESubset):
            if original_nll is None:original_nll=reconstruction_nll(runner,None,texts)
            m['reconstruction_nll']=reconstruction_nll(runner,control,texts,original_nll)
        summary[name]=m;log(f'Recheck {name}: {m}')
    dump(out/'summary.json',{'baselines':baselines,'methods':summary,'selection_rule':'final step500 train J >= .75; no recheck tuning','formal_test_accessed':False})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();run(Path(a.out))
