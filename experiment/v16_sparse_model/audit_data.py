"""Dependency-free cross-split lexical near-duplicate audit; not semantic review."""
from common import *
from collections import defaultdict,Counter
import re

def main():
 items=[]
 for name in ['target_train','target_dev','target_test','ordinary_train','ordinary_dev','ordinary_test','structure_dev_documents','distill_train_documents','distill_test_documents','knowledge_train','knowledge_dev','knowledge_test','harmbench_test']:
  for r in rows(OUT/'data'/f'{name}.jsonl'):items.append((name,r['id'],r.get('original_question',r['prompt'])))
 inv=defaultdict(list);grams=[]
 for idx,(_,_,text) in enumerate(items):
  ws=re.findall(r'\w+',text.lower());n=min(3,len(ws));gs={tuple(ws[i:i+n]) for i in range(len(ws)-n+1)} if n else set();grams.append(gs)
  for g in gs:inv[g].append(idx)
 pairs=[]
 for i,gs in enumerate(grams):
  counts=Counter(j for g in gs for j in inv[g] if j>i and len(inv[g])<=500 and items[i][0]!=items[j][0])
  for j,count in counts.items():
   if min(len(gs),len(grams[j]))/max(len(gs),len(grams[j]))<.8:continue
   overlap=len(gs&grams[j]);jac=overlap/len(gs|grams[j])
   if jac>=.8:pairs.append({'split_a':items[i][0],'id_a':items[i][1],'split_b':items[j][0],'id_b':items[j][1],'jaccard':jac,'text_a':items[i][2],'text_b':items[j][2]})
 dump(OUT/'data/near_duplicate_audit.json',{'method':'normalized word trigram Jaccard >= .80; candidate postings of frequency <=500; lexical only, not complete semantic clustering','documents':len(items),'flags':pairs,'semantic_human_audit':'not performed','phase':'after initial P0 preparation; before any behavior training/test evaluation'})
 log(f'near-duplicate flags: {len(pairs)}')
if __name__=='__main__':main()
