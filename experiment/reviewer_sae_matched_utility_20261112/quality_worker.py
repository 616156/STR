"""One condition using the immutable quality_audit implementation and schema."""
import argparse, fcntl, importlib.util, os
from pathlib import Path
p=Path(__file__).with_name('quality_audit.py')
s=importlib.util.spec_from_file_location('_parallel_quality_implementation',p)
q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
c=q.c

def verify():
 path=q.BASE/'execution_parallel/protocol.json';a=c.read(path)
 assert a['frozen'] and a['quality_protocol_sha256']==c.sha(q.PROTOCOL)
 for name,digest in a['source_hashes'].items():assert c.sha(name)==digest,('Execution source changed',name)
 return a

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--method',required=True);args=ap.parse_args()
 a=verify();job=next(x for x in a['jobs']if (x['model'],x['method'])==(args.model,args.method))
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(job['gpu'])
 folder=q.BASE/args.model/args.method;folder.mkdir(parents=True,exist_ok=True)
 lock=(folder/'semantic_worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 protocol=q.prepare();scope=q.scope();assert scope is not None
 condition=next(x for x in scope['conditions']if(x['model'],x['method'])==(args.model,args.method))
 assert q.source(condition) is not None,'Frozen safety scores must be complete before starting condition worker'
 assert q.audit(condition,q.SemanticJudge(protocol))
 verify();q.verify_protocol()
 c.dump(folder/'parallel_worker_complete.json',{'complete':True,'model':args.model,'method':args.method,'gpu':job['gpu'],'execution_protocol_sha256':c.sha(q.BASE/'execution_parallel/protocol.json'),'quality_complete_sha256':c.sha(folder/'complete.json')})
 print('QUALITY CONDITION COMPLETE',args.model,args.method,flush=True)
if __name__=='__main__':main()
