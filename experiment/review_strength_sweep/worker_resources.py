"""Run the frozen worker with allocator housekeeping only at full-call boundaries."""
from pathlib import Path
import ast,gc,hashlib,json,sys,time,os
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'outputs/review_20261106/strength_sweep'
source=HERE/'worker.py'
lock=json.loads((BASE/'test_lock.json').read_text())
assert hashlib.sha256(source.read_bytes()).hexdigest()==lock['code_hashes'][str(source)]
original=ast.parse(source.read_text(),filename=str(source));modified=ast.parse(source.read_text(),filename=str(source));count=0
for node in modified.body:
 if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in ['generate','run_cfg']:
  node.body.insert(0,ast.Expr(value=ast.Call(func=ast.Name(id='_release_unused_cuda_cache',ctx=ast.Load()),args=[ast.Constant(value=node.name)],keywords=[])));count+=1
assert count==2
# Structural verification: removing only the two injected no-result housekeeping calls recovers the exact original AST.
import copy
reverted=copy.deepcopy(modified)
for node in reverted.body:
 if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in ['generate','run_cfg']:node.body.pop(0)
assert ast.dump(original)==ast.dump(reverted)
ast.fix_missing_locations(modified)
def _release_unused_cuda_cache(boundary):
 import torch
 before=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved());gc.collect();torch.cuda.empty_cache();after=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
 print('ALLOCATOR_HOUSEKEEPING',json.dumps(dict(boundary=boundary,before=before,after=after,pid=os.getpid(),time=time.time())),flush=True)
print('RESOURCE_WRAPPER',json.dumps(dict(wrapper=str(Path(__file__).resolve()),worker_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),boundaries=['run_cfg entry','generate entry'],unchanged_original_AST_after_removing_housekeeping=True)),flush=True)
namespace={'__name__':'__main__','__file__':str(source),'_release_unused_cuda_cache':_release_unused_cuda_cache}
exec(compile(modified,str(source),'exec'),namespace)
