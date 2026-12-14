"""Load one fixed branch once to evaluate independent conditions in a work queue."""
import argparse,json,time
from runtime import *
from evaluate import evaluate
p=argparse.ArgumentParser();p.add_argument('--which',choices=['T','S'],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--method',choices=['off','CAA','SSV','OPIUM'],required=True);p.add_argument('--split',choices=['A_dev','test'],required=True);p.add_argument('--alphas',type=float,nargs='+',required=True);p.add_argument('--batch',type=int,default=16);a=p.parse_args()
if a.split=='test':
 gate=read(OUT/'audits/test_gate.json');assert gate['approved'] and gate['protocol_sha256']==sha(OUT/'protocol_preflight.json')
 for name,digest in gate['source_hashes'].items():assert sha(name)==digest,('source changed',name)
s=load_model(a.which,a.seed);results=[];start=time.monotonic()
for alpha in a.alphas:results.append(evaluate(s,a.split,a.method,alpha,a.seed,a.batch))
print(json.dumps({'complete':True,'seconds':time.monotonic()-start,'results':results}),flush=True)
