"""Evaluation-only alpha1 worker. No fitting or checkpoint selection is available."""
import argparse
import sys
import time
from transfer_runtime import *
from transfer_targets import evaluate,check_label_scoring


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=MODELS,required=True);parser.add_argument('--task',choices=TASKS,required=True)
    parser.add_argument('--base',type=Path,default=BASE);parser.add_argument('--data-manifest',type=Path,default=DATA_MANIFEST)
    parser.add_argument('--mode',choices=['target','smoke','prepare'],default='target')
    parser.add_argument('--groups',default='T,S42,S43,S44');parser.add_argument('--splits',default='test')
    args=parser.parse_args()
    groups=args.groups.split(',');splits=args.splits.split(',')
    assert groups and len(groups)==len(set(groups)) and all(g in ('T','S42','S43','S44') for g in groups)
    assert splits and all(s in ('dev','test') for s in splits)
    if args.mode=='prepare':
        out,protocol=initialize(args.model,args.task,args.base,args.data_manifest)
        print(json.dumps(dict(status='PREPARED',out=str(out),protocol_sha256=sha(out/'protocol.json'),configs=configs())),flush=True);return
    rt=Runtime(args.model,args.task,args.base,args.data_manifest)
    execution_dir=args.base/'workers'/args.model/args.task/args.mode/('_'.join(groups)+'__'+'_'.join(splits))
    execution_dir.mkdir(parents=True,exist_ok=True)
    source_files=[Path(__file__).resolve(),CODE/'transfer_runtime.py',CODE/'transfer_targets.py']
    execution=dict(argv=sys.argv,started_unix=time.time(),pid=os.getpid(),cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
        protocol_sha256=sha(rt.out/'protocol.json'),source_sha256={str(p):sha(p) for p in source_files},mode=args.mode,
        groups=groups,splits=splits,torch_version=rt.torch.__version__,cuda_version=rt.torch.version.cuda,
        control_retraining=False,TC_retraining=False)
    dump(execution_dir/'execution.json',execution);results=[]
    for group in groups:
        which='T' if group=='T' else 'S';seed=42 if which=='T' else int(group[1:])
        with rt.use(which,seed) as s:
            smoke=check_label_scoring(s,rows(s.out/'data/target_dev.jsonl'))
            dump(execution_dir/f'smoke_{group}.json',smoke)
            if args.mode=='smoke':continue
            chosen=[c for c in configs() if c['which']==which and (which=='T' or c['seed']==seed)]
            for config in chosen:
                for split in splits:
                    result=evaluate(s,config,split);results.append(dict(config=config,split=split,summary=result['summary']))
            dump(execution_dir/'progress.json',dict(last_group=group,results=results))
    dump(execution_dir/'complete.json',dict(execution_sha256=sha(execution_dir/'execution.json'),results=results,seconds=time.time()-execution['started_unix']))

if __name__=='__main__':main()
