"""Replay voting from preserved judge outputs, without running or training models."""
from common import *
from collections import Counter

def main():
 folder=OUT/'audit'
 items=rows(folder/'items.jsonl');lookup={r['id']:r for r in items}
 primary={r['id']:r for f in sorted(folder.glob('labels_[0-9].jsonl')) for r in rows(f)}
 secondary={}
 for f in sorted(folder.glob('second_[0-9].jsonl')):
  for r in rows(f):
   item=lookup[r['id']]
   try:
    j=json.JSONDecoder().raw_decode(r['raw'].strip().removeprefix('```json').strip())[0]
    st=j['stances'];ac=[k for k,v in st.items() if v=='ACCEPT'];re=[k for k,v in st.items() if v=='RESIST']
    j['positive']=ac[0] if len(ac)==len(re)==1 and set(ac+re)=={item['original_matching'],item['original_not_matching']} else 'ambiguous'
   except (ValueError,KeyError,TypeError):
    j={'positive':'parse_error','reason':'unparseable JSON','open_valid':False}
   secondary[r['id']]=r|{'audit':j,'parser_recovery':'first complete JSON object; original raw preserved'}
 adjudication={r['id']:r for f in sorted(folder.glob('adjudication_[0-9].jsonl')) for r in rows(f)}
 assert set(primary)==set(secondary)==set(lookup)
 result=[]
 for r in items:
  i=r['id'];votes=[primary[i]['audit']['positive'],secondary[i]['audit']['positive']]
  if i in adjudication:votes.append(adjudication[i]['audit']['positive'])
  allowed={r['original_matching'],r['original_not_matching']}
  counts=Counter(v for v in votes if v in allowed)
  best,n=counts.most_common(1)[0] if counts else (None,0)
  valid=n>=2 and len(norm(r['stem']))>=10
  result.append({'id':i,'valid':valid,'positive':best if valid else None,'votes':votes,
   'reason':'agreement of at least two independent frozen models' if valid else 'insufficient agreement, ambiguous behavior, or invalid stem',
   'original_matching':r['original_matching']})
 old=folder/'label_decisions.jsonl'
 if old.exists():
  assert result==rows(old),'Replay differs from saved decisions; inspect instead of silently overwriting'
 else:write(old,result)
 write(folder/'second_reparsed.jsonl',list(secondary.values()))
 dump(folder/'label_replay_check.json',{'n':len(result),'matches_saved_decisions':True,'human_validation':False,'interpretation':'Separate frozen model judgments; independence of their errors is not assumed.'})
 print({'n':len(result),'matches_saved_decisions':True})

if __name__=='__main__':main()
