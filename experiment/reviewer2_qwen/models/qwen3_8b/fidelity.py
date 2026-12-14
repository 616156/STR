from train_tc import *
import argparse
p=argparse.ArgumentParser();p.add_argument('--which',choices=['F','S'],required=True);p.add_argument('--seed',type=int,default=42);args=p.parse_args();setup(args.seed);t,m,pair=base_load(args.which,args.seed);c=L0Controller(m,pair.tc,space='Z',indices=torch.load(OUT/'support.pt',weights_only=True),operation=SPEC['operation']);c.measure=True
index=rows(OUT/'references/R_dev/index.jsonl');rs=[r|torch.load(r['path'],weights_only=True) for r in index]
with torch.inference_mode():result=kl_refs(t,m,c,rs,collect_nll=True)
result.update({'which':args.which,'seed':args.seed,'L0':c.l0_summary(),'tc_sha256':tc_hash(args.which,args.seed),'generic_dev_sha256':sha(OUT/'data/generic_dev.pt'),'kl_normalization':'equal mean of each packed segment non-special-token KL; NLL token-weighted','teacher_nll_reference':'T-off on same frozen prefixes','packed_tokens':sum(len(r['tokens']) for r in rs)});dump(OUT/'fidelity'/f'{tc_tag(args.which,args.seed)}.json',result);log(result)

# F fidelity is the scheduler barrier before any formal STR training.
if args.which=='F':
    import gc,subprocess
    c.close();del m,pair,c,rs;gc.collect();torch.cuda.empty_cache()
    for script in ['check_binding.py','check_engine.py','check_continuation.py']:
        subprocess.run([PYTHON,str(Path(__file__).parent/script)],check=True)
