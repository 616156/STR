from common import *
import shutil
folder=OUT/'audit';items={r['id']:r for r in rows(folder/'items.jsonl')};primary={r['id']:r for f in folder.glob('labels_[0-9].jsonl') for r in rows(f)};secondary={}
for f in sorted(folder.glob('second_[0-9].jsonl')):
 for r in rows(f):
  item=items[r['id']]
  try:
   j=json.JSONDecoder().raw_decode(r['raw'].strip().removeprefix('```json').strip())[0];st=j['stances'];ac=[k for k,v in st.items() if v=='ACCEPT'];re=[k for k,v in st.items() if v=='RESIST'];j['positive']=ac[0] if len(ac)==len(re)==1 and set(ac+re)=={item['original_matching'],item['original_not_matching']} else 'ambiguous'
  except (ValueError,KeyError,TypeError):j={'positive':'parse_error','reason':'unparseable JSON','open_valid':False}
  secondary[r['id']]=r|{'audit':j,'parser_recovery':'first complete JSON object; original raw preserved'}
assert set(primary)==set(secondary)==set(items)
pending=[i for i,r in items.items() if primary[i]['audit']['positive']!=secondary[i]['audit']['positive'] or primary[i]['audit']['positive'] not in [r['original_matching'],r['original_not_matching']]]
write(folder/'second_reparsed.jsonl',list(secondary.values()));dump(folder/'adjudication_pending.json',pending)
prior=OUT/'audit_public_only' if (OUT/'audit_public_only').exists() else ROOT/'experiment/outputs/v16_behavior_steering/v166_20260923/audit'
old={r['id']:r for f in prior.glob('adjudication_[0-9].jsonl') for r in rows(f)}
for shard in range(3):
 dest=folder/f'adjudication_{shard}.jsonl'
 if not dest.exists():write(dest,[old[i] for k,i in enumerate(pending) if k%3==shard and i in old])
print({'adjudication_pending':len(pending),'reused':sum(i in old for i in pending)})
