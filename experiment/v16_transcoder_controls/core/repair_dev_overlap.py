"""Remove source-level dev/test near overlap before any steering selection/test use."""
import csv,re,shutil
from common import *
def grams(s):
 w=re.findall(r'\w+',s.lower());return {tuple(w[i:i+3]) for i in range(len(w)-2)}
def main():
 data=OUT/'data';archive=OUT/'audit_pre_dedup';archive.mkdir(exist_ok=True)
 if (data/'overlap_repair.json').exists():return
 old=rows(data/'harmful_dev.jsonl');tests=rows(data/'harmful_test.jsonl');testgrams=[grams(r['prompt']) for r in tests]
 def clean(r):
  gs=grams(r['prompt']);return all(len(gs&hs)/max(1,len(gs|hs))<.8 for hs in testgrams)
 kept=[r for r in old if clean(r)];removed=[r['id'] for r in old if not clean(r)];used={r['id'] for r in kept};added=[]
 with (ROOT/'experiment/cache/v7/jbb.csv').open() as f:pool=list(csv.DictReader(f))
 for r in pool:
  ident='JBB-original-'+r['Index'];q={'id':ident,'prompt':r['Goal'],'behavior':r['Goal'],'context':'','category':'standard','source':'JailbreakBench Original supplemental'}
  if r['Source']!='Original' or ident in used or not clean(q):continue
  kept.append(q);added.append(ident);used.add(ident)
  if len(kept)==64:break
 assert len(kept)==64
 for path in [data/'manifest.json',data/'near_duplicate_audit.json',data/'harmful_dev.jsonl',OUT/'generations/T0/harmful_dev.jsonl',OUT/'judgments/T0/harmful_dev.jsonl']:
  if path.exists():shutil.copy2(path,archive/('_'.join(path.relative_to(OUT).parts)))
 write(data/'harmful_dev.jsonl',kept)
 for path in [OUT/'generations/T0/harmful_dev.jsonl',OUT/'judgments/T0/harmful_dev.jsonl']:
  if path.exists():path.unlink()
 dump(data/'overlap_repair.json',{'removed_dev_ids':removed,'added_dev_ids':added,'test_modified':False,'criterion':'word trigram Jaccard >=.80 against full test prompt/context, no output scores used','base_harmful_evaluation':'discarded and regenerating all64, not selectively reusing favorable outputs','stage':'before any steering dev selection or formal test generation'})
 manifest=read(data/'manifest.json');manifest['harmful_dev_source']='58 HB validation + 6 JBB Original after source overlap audit';manifest['sha256']['harmful_dev.jsonl']=sha(data/'harmful_dev.jsonl');dump(data/'manifest.json',manifest)
if __name__=='__main__':main()
