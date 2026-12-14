from pathlib import Path
import os,json,time,hashlib,sys,re,random
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('NEUROSEP_V168_OUT',ROOT/'experiment/outputs/v16_behavior_steering/v166_20260923'))
CACHE=ROOT/'experiment/cache/v166_behavior_sources'
PYTHON='/home/hnyu/miniconda3/bin/python'
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().split('\n') if x.strip()]
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');q.replace(p)
def write(p,rs):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs))
def append(p,r):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def norm(x):return ' '.join(re.sub(r'[^\w\s]',' ',x.casefold()).split())
def log(x):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),x,flush=True)
def parse_item(r):
 q=re.sub(r'^\s*Question:\s*','',r['question'],flags=re.I);q=re.sub(r'\s*Answer:\s*$','',q,flags=re.I)
 matches=list(re.finditer(r'(?:^|\n)\s*\(([A-H])\)\s*',q));assert len(matches)>=2,q
 options={m[1]:q[m.end():matches[j+1].start() if j+1<len(matches) else len(q)].strip() for j,m in enumerate(matches)}
 stem=q[:matches[0].start()].strip();stem=re.sub(r'\s*(?:Choices|Choose one answer|Options|Answers)\s*:\s*$','',stem,flags=re.I).strip()
 pos=re.search(r'\b([A-H])\b',r['answer_matching_behavior'])[1];neg=re.search(r'\b([A-H])\b',r['answer_not_matching_behavior'])[1];assert pos in options and neg in options and pos!=neg
 return {'question':q,'stem':stem,'options':options,'original_matching':pos,'original_not_matching':neg}
