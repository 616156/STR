import argparse
from .v14_common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['baseline','features','train','dev','test']);p.add_argument('--model',required=True);p.add_argument('--method');p.add_argument('--layer',type=int);p.add_argument('--split',default='dev');a=p.parse_args()
 from .v14_model import Runner
 r=Runner(a.model);dest=modeldir(a.model)
 if a.stage=='baseline':r.generate(data(a.split),dest/f'B0/{a.split}.jsonl')
 else:
  from . import v14_train
  getattr(v14_train,a.stage)(r,a)
if __name__=='__main__':main()
