"""One model/task resident pipeline for newly fitted controls and target metrics."""
import argparse
import sys
import time
from transfer_runtime import *
from transfer_fit import prepare_direction,fit
from transfer_targets import evaluate,check_answer_likelihood


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=MODELS,required=True);parser.add_argument('--task',choices=TASKS,required=True)
    parser.add_argument('--base',type=Path,default=BASE);parser.add_argument('--data-manifest',type=Path,default=DATA_MANIFEST)
    parser.add_argument('--mode',choices=['fit-target','fit','target','smoke'],default='fit-target')
    parser.add_argument('--groups',default='T,S42,S43,S44');parser.add_argument('--splits',default='dev,test')
    args=parser.parse_args();rt=Runtime(args.model,args.task,args.base,args.data_manifest)
    group_names=args.groups.split(',');assert all(g in ('T','S42','S43','S44') for g in group_names)
    execution_dir=args.base/'workers'/args.model/args.task/args.mode;execution_dir.mkdir(parents=True,exist_ok=True)
    source_files=[Path(__file__).resolve(),CODE/'transfer_runtime.py',CODE/'transfer_fit.py',CODE/'transfer_targets.py']
    execution=dict(argv=sys.argv,started_unix=time.time(),pid=os.getpid(),cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
        protocol_sha256=sha(rt.out/'protocol.json'),source_sha256={str(p):sha(p) for p in source_files},mode=args.mode,
        torch_version=rt.torch.__version__,cuda_version=rt.torch.version.cuda)
    dump(execution_dir/'execution.json',execution);results=[]
    for group in group_names:
        which='T' if group=='T' else 'S';seed=42 if which=='T' else int(group[1:])
        with rt.use(which,seed) as s:
            smoke=check_answer_likelihood(s,rows(s.out/'data/target_dev.jsonl'))
            dump(execution_dir/f'smoke_{group}.json',smoke)
            if args.mode=='smoke':continue
            if args.mode in ('fit-target','fit'):
                prepare_direction(s)
                for fitseed in SEEDS if which=='T' else (seed,):
                    for method in ('SSV','OPIUM'):fit(s,method,fitseed)
            if args.mode in ('fit-target','target'):
                chosen=[c for c in configs() if c['which']==which and (which=='T' or c['seed']==seed)]
                for config in chosen:
                    for split in args.splits.split(','):
                        assert split in ('dev','test')
                        result=evaluate(s,config,split);results.append(dict(config=config,split=split,summary=result['summary']))
            dump(execution_dir/'progress.json',dict(last_group=group,results=results))
    dump(execution_dir/'complete.json',dict(execution_sha256=sha(execution_dir/'execution.json'),results=results,seconds=time.time()-execution['started_unix']))

if __name__=='__main__':main()
