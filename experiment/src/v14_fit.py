import argparse,time,fcntl
from .v14_common import *
from .v14_model import Runner
from . import v14_train as t
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--layer',type=int,required=True);a=p.parse_args()
assert (modeldir(a.model)/'features.pt').exists()
lock=(modeldir(a.model)/f'fit_l{a.layer}.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX)
if (modeldir(a.model)/f'fit_l{a.layer}.complete.json').exists():raise SystemExit(0)
r=Runner(a.model)
for method in cfg()['methods']:
 a.method=method;t.train(r,a);t.dev(r,a)
dump(modeldir(a.model)/f'fit_l{a.layer}.complete.json',{'status':'COMPLETE','config_sha':sha(CONFIG)})
