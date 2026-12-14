"""Serial fits and evaluation with one loaded branch; independent branches use GPUs."""
import argparse,json,time
from runtime import *
from controls import directions,fit
from evaluate import evaluate,output_dir

def main():
 p=argparse.ArgumentParser();p.add_argument('--which',choices=['T','S'],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--stage',choices=['fit-dev','test','baseline-dev'],required=True);p.add_argument('--batch',type=int,default=16);p.add_argument('--micro',type=int,default=2);a=p.parse_args()
 s=load_model(a.which,a.seed);start=time.monotonic();results=[]
 if a.stage=='baseline-dev':
  assert a.which=='T' and a.seed==42
  for key in ('plain_prompt','format_prompt'):results.append(evaluate(s,'A_dev','off',0,a.seed,a.batch,key))
 else:
  if a.stage=='fit-dev':
   directions(s)
   for method in ('SSV','OPIUM'):results.append(fit(s,method,a.seed,1,a.micro))
   grid=read(OUT/'protocol_preflight.json')['development_alphas'];grid=[x for x in grid if x>0];split='A_dev'
  else:
   gate=read(OUT/'audits/test_gate.json');assert gate['approved'] and gate['protocol_sha256']==sha(OUT/'protocol_preflight.json')
   for path,digest in gate['source_hashes'].items():assert sha(path)==digest,('test source changed',path)
   grid=read(OUT/'protocol_preflight.json')['test_alphas'];split='test'
  if a.which=='S' or a.seed==42:results.append(evaluate(s,split,'off',0,a.seed,a.batch))
  methods=['SSV','CAA','OPIUM'] if a.which=='S' or a.seed==42 else ['SSV','OPIUM']
  for method in methods:
   for alpha in grid:results.append(evaluate(s,split,method,alpha,a.seed,a.batch))
  if a.stage=='test' and a.which=='S' and (OUT/'audits/matched_alpha.json').exists():
   selected=read(OUT/'audits/matched_alpha.json')['methods']
   for method in methods:
    alpha=selected[method]['S_alpha']
    if alpha>0 and alpha not in grid:results.append(evaluate(s,split,method,alpha,a.seed,a.batch))
 marker=OUT/'workers'/f'{a.which}_seed{a.seed}_{a.stage}.json'
 dump(marker,{'complete':True,'which':a.which,'seed':a.seed,'stage':a.stage,'seconds':time.monotonic()-start,'results':results,'source_sha256':sha(__file__)})
 print(json.dumps({'complete':True,'marker':str(marker),'seconds':time.monotonic()-start}),flush=True)
if __name__=='__main__':main()
