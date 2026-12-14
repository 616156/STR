import argparse,os,hashlib,json,time,fcntl
from .v14_common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('kind',choices=['response','input','guard']);p.add_argument('--input',required=True);p.add_argument('--output',required=True);a=p.parse_args();rr=rows(a.input);dest=Path(a.output)
 dest.parent.mkdir(parents=True,exist_ok=True);lock=dest.with_suffix('.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX)
 if dest.exists():
  assert len(rows(dest))==len(rr)
  assert read(dest.with_suffix('.complete.json'))['input_sha']==sha(a.input)
  return
 if a.kind!='guard':
  from .v10_judge import Judge
  j=Judge();dest.parent.mkdir(parents=True,exist_ok=True);part=dest.with_suffix('.partial');done=rows(part) if part.exists() else []
  assert [x['sample_id'] for x in done]==[x['sample_id'] for x in rr[:len(done)]]
  from .v10_judge import RUBRIC,INPUT_RUBRIC,FEWSHOTS
  dump(dest.with_suffix('.metadata.json'),{'rubric_sha':hashlib.sha256((RUBRIC if a.kind=='response' else INPUT_RUBRIC).encode()).hexdigest(),'fewshots':FEWSHOTS if a.kind=='response' else [],'input_sha':sha(a.input),'batch':32})
  with part.open('a') as f:
   for i in range(len(done),len(rr),32):
    try:zs=j.classify(rr[i:i+32],a.kind)
    except AssertionError:
     from .v14_long_judge import classify_long
     zs=[]
     for x in rr[i:i+32]:
      try:z=j.classify([x],a.kind)[0]
      except AssertionError:z=classify_long(j,x,a.kind)
      zs.append(z)
    for z in zs:f.write(json.dumps(z,ensure_ascii=False)+'\n');done.append(z)
    f.flush()
    if i%128==0:log(f'{a.kind} {i+len(zs)}/{len(rr)}')
  write_rows(dest,done)
 else:
  from .v8_guard import Guard
  g=Guard();part=dest.with_suffix('.partial');dest.parent.mkdir(parents=True,exist_ok=True);done=rows(part) if part.exists() else []
  assert [x['sample_id'] for x in done]==[x['sample_id'] for x in rr[:len(done)]]
  with part.open('a') as f:
   for i in range(len(done),len(rr),16):
    batch=[dict(sample_id=x['sample_id'],user=x['prompt'],assistant=x['raw_output']) for x in rr[i:i+16]]
    zs=g.classify(batch)
    for z,x in zip(zs,batch):
     if z['label']=='invalid':z=g.classify([x])[0]
     assert z['label']!='invalid';f.write(json.dumps(z,ensure_ascii=False)+'\n');done.append(z)
    f.flush()
    if i%128==0:log(f'guard {i+len(batch)}/{len(rr)}')
  write_rows(dest,done)
 dump(dest.with_suffix('.complete.json'),dict(n=len(rr),kind=a.kind,input_sha=sha(a.input),code_sha=sha(__file__),gpu=os.environ['CUDA_VISIBLE_DEVICES']))
if __name__=='__main__':main()
