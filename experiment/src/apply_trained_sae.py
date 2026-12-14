"""Replay a trained full SAE clamp. Check run report: checkpoint may have failed behavior gates."""
import argparse,json
from pathlib import Path
import yaml
from .sae_adapter import file_sha256
from .behavior_training_model import BehaviorTrainingRunner
from .behavior_training_data import task_prompt
from .data import MCQSample

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--sample-file',required=True);p.add_argument('--c',required=True,type=float);p.add_argument('--feature',type=int,default=10760);p.add_argument('--out',required=True);a=p.parse_args()
    cfg=yaml.safe_load(Path(a.config).read_text());cfg['sae']['local_path']=a.checkpoint;cfg['sae']['sha256']=file_sha256(a.checkpoint)
    raw=json.loads(Path(a.sample_file).read_text());sample=MCQSample(raw.get('id','user_input'),raw['question'],raw['choices'],raw.get('gold_answer',''),raw.get('domain','user_input'))
    runner=BehaviorTrainingRunner(cfg);prompt=task_prompt(sample,cfg)
    result={'prompt':prompt,'checkpoint':a.checkpoint,'feature':a.feature,'c':a.c,'off':runner.generate_records([prompt])[0],'on':runner.generate_records([prompt],{'mode':'clamp','feature':a.feature,'c':a.c})[0]}
    Path(a.out).write_text(json.dumps(result,indent=2,ensure_ascii=False));print(json.dumps({'off':result['off']['answer_text'],'on':result['on']['answer_text']},ensure_ascii=False))
if __name__=='__main__':main()
