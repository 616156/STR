import gc,json,time
from runtime import *
from evaluate import evaluate
start=time.monotonic();results=[]
for seed in (42,43,44):
 assert read(OUT/'tc'/str(seed)/'complete.json')['complete']
 s=load_model('S',seed);results.append(evaluate(s,'A_dev','off',0,seed,16));s.c.close();del s;gc.collect();torch.cuda.empty_cache()
print(json.dumps({'complete':True,'seconds':time.monotonic()-start,'results':results}),flush=True)
