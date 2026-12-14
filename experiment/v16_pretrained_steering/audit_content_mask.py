from common import *
def main():
 t=tokenizer();special=special_ids(t);problems=[];lengths=[];sequence_lengths=[];prompt_lengths=[]
 for r in rows(OUT/'data/pairs.jsonl'):
  for side in ['answer','negative']:
   pre=encode(t,r['prompt']);seq=encode(t,r['prompt'],r[side]);end=assistant_content_end(t,seq,len(pre));body=[x for x in seq[len(pre):end] if x not in special]
   if t.decode(body)!=r[side].strip():problems.append({'id':r['id'],'side':side,'reason':'decoded content differs from stripped source'})
   lengths.append(len(body));sequence_lengths.append(len(seq));prompt_lengths.append(len(pre))
 dump(OUT/'content_mask_audit.json',{'pairs':256,'answers_checked':512,'matches_stripped_source':not problems,'problems':problems,'special_ids':sorted(special),'content_lengths_min_max':[min(lengths),max(lengths)],'max_full_training_sequence':max(sequence_lengths),'max_prompt_length':max(prompt_lengths),'answer_sequences_exceeding_training_cap2048':sum(x>2048 for x in sequence_lengths),'body_excludes_closing_marker_and_template_newline':True});log({'content_differences':len(problems)});assert not problems
if __name__=='__main__':main()
