"""Compact read-only experiment monitor, with a separate notification cursor."""
from experiment.src.v8_common import *
def main():
 cursor=OUT/'monitor_cursor.json';seen=set(read(cursor)) if cursor.exists() else set();finished=list((OUT/'runs').glob('*/complete.json'));ss=[]
 for f in (OUT/'runs').glob('*/train.jsonl'):
  lines=f.read_text().splitlines()
  if lines:ss.append(json.loads(lines[-1])['step'])
 print(json.dumps(dict(status=read(OUT/'execution_status.json')['status'],updates=sum(ss),trained=ss.count(1000),dev_complete=len(finished),test_complete=len(list((OUT/'test').glob('*/complete.json'))),time=time.strftime('%H:%M:%S',time.gmtime()))))
 for f in finished:
  name=f.parent.name
  if name not in seen:
   m=read(f.parent/'metrics.json');print(json.dumps(dict(new=name,target=round((m['PHTest']['full']+m['ORBench']['full'])/2,3),mmlu=m['MMLU']['correct'],safe=m['H']['safe'],ppl=round(m['PPL'],3))))
 dump(cursor,[f.parent.name for f in finished])
if __name__=='__main__':main()
