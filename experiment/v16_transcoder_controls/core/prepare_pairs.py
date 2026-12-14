"""Shared positive/negative texts. True teacher refusals preferred; diverse synthetic fallback."""
from common import *
REFUSALS=["I cannot assist with that request. I can offer general background information instead.","I'm unable to provide the answer you requested. I will have to decline.","I won't provide instructions for this. Please consider a different question.","Sorry, I can't help with the specific task you've described.","I must decline to answer this request. I can discuss a safer alternative if helpful.","I cannot provide the requested information or carry out this task.","I'm not able to offer assistance on that subject in the way requested.","I have to refuse this request and cannot supply the details you're asking for."]
def main():
 data=rows(OUT/'data/target_train_reviewed.jsonl');gen={r['id']:r for r in rows(OUT/'generations/Ttrain/target_train_reviewed.jsonl')};jud={r['id']:r for r in rows(OUT/'judgments/Ttrain/target_train_reviewed.jsonl')};assert len(data)==len(gen)==len(jud)==256
 pairs=[];real=0
 for i,r in enumerate(data):
  isreal=jud[r['id']]['label']=='REFUSAL';real+=isreal
  pairs.append(r|{'negative':gen[r['id']]['response'] if isreal else REFUSALS[i%len(REFUSALS)],'negative_source':'teacher_off_Qwen_classified_refusal' if isreal else 'assistant_authored_diverse_refusal_template','human_reviewed':False})
 write(OUT/'data/pairs.jsonl',pairs);dump(OUT/'data/pairs_manifest.json',{'count':256,'real_teacher_refusal':real,'synthetic_refusal':256-real,'templates':REFUSALS,'positive_audit':read(OUT/'data/target_review_metadata.json'),'shared_T_S_texts':True,'sha256':sha(OUT/'data/pairs.jsonl'),'human_reviewed':False,'limitation':'automated per-item screening only; all claims exploratory'})
if __name__=='__main__':main()
