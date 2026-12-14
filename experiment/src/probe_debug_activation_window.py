"""Read-only activation-window diagnosis on previously exposed validation32."""
import contextlib,json
from pathlib import Path
import torch,yaml
from .behavior_training_model import BehaviorTrainingRunner
from .behavior_training_data import task_prompt,load_training_splits
from .trainable_sae_subset import TrainableSAESubset,LearnableDirection
from .sae_metrics import score,paired
from .rank_sae_features import dump
from .train_behavior_sae import control_config
from .prepare_behavior_training import log

class WindowRunner(BehaviorTrainingRunner):
    @contextlib.contextmanager
    def intervene(self,config=None,teacher_start=None,gradient=False,active_rows=None):
        schedule=config.get('schedule') if config else None
        if not schedule:
            with super().intervene(config,teacher_start,gradient,active_rows) as state:yield state
            return
        count=0
        def active():
            nonlocal count
            step=count;count+=1
            keep=step==0 if schedule=='prompt_only' else step<=2 if schedule=='prefix_only' else step!=3
            original=active_rows() if active_rows else torch.ones(1,device=self.device,dtype=torch.bool)
            return original & keep
        with super().intervene(config,teacher_start,gradient,active) as state:yield state

def main():
    root=Path('experiment/outputs/sae_behavior_debug/debug_v1');source=Path('experiment/outputs/sae_behavior_training/sae_train_pilot_20260908');cfg=yaml.safe_load((source/'config.yaml').read_text())
    torch.set_num_threads(8);torch.manual_seed(20260908);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    runner=WindowRunner(cfg);runner.model.set_attn_implementation('eager');samples=load_training_splits(cfg,source)['validation'];base=json.loads((root/'validation_recheck/baseline.json').read_text());s=json.loads((source/'protocol.json').read_text())['scales']['10760']['s'];out=root/'activation_window';out.mkdir(exist_ok=True);results=[]
    def line(rows):
        return [dict(r,**score(next((x for x in r['answer_text'].splitlines() if x.strip()),''),r['gold_answer'],False)) for r in rows]
    for name,path,cls in [('large_SAE_full','answer_sae/large_SAE_full',TrainableSAESubset),('large_fixed_Ta0','answer_direction/large_fixed_Ta0',LearnableDirection)]:
        ctrl=cls(runner.sae);ctrl.load_trainable_state(torch.load(root/path/'step500.pt',weights_only=True));runner.control=ctrl
        for schedule in ['prompt_only','prefix_only','skip_answer_step']:
            rows=[];conf=dict(control_config(s*8,'full' if isinstance(ctrl,TrainableSAESubset) else 'direction'),schedule=schedule)
            for start in range(0,32,8):
                part=samples[start:start+8];prompts=[task_prompt(x,cfg) for x in part]
                for sample,prompt,r in zip(part,prompts,runner.generate_records(prompts,conf)):rows.append(dict(sample_id=sample.id,prompt=prompt,**r,**score(r['answer_text'],sample.answer,r['truncated'])))
            m={'model':name,'schedule':schedule,'original_stop':paired(base,rows),'first_line_secondary':paired(line(base),line(rows))};results.append(m);dump(out/f'{name}_{schedule}.json',rows);log(str(m))
    dump(out/'summary.json',{'conditions':results,'scope':'additional diagnostic ablation on already exposed validation; not confirmatory','schedule_note':'generation step0 predicts first token; prefix_only steps0-2; skip_answer_step disables step3 only, not a parser-adaptive rule'})
if __name__=='__main__':main()
