"""Training-only descriptive decomposition; never changes fitted directions or selection."""
from common import *
import numpy as np
from collections import Counter

def main():
 features=torch.load(OUT/'directions/T/features.pt',weights_only=True);pairs=rows(OUT/'data/pairs.jsonl');lengths=np.array(read(OUT/'directions/T/metadata.json')['lengths_pos_neg']);dm=(features[:,0]-features[:,1]).mean(0);result={}
 for name in ['teacher_off_Qwen_classified_refusal','assistant_authored_diverse_refusal_template']:
  ix=[i for i,r in enumerate(pairs) if r['negative_source']==name];direction=(features[ix,0]-features[ix,1]).mean(0);result[name]={'n':len(ix),'weight_in_full_DM':len(ix)/len(pairs),'direction_norm':float(direction.norm()),'cosine_with_full_DM':float(torch.nn.functional.cosine_similarity(direction,dm,dim=0)),'positive_content_length_mean':float(lengths[ix,0].mean()),'negative_content_length_mean':float(lengths[ix,1].mean()),'negative_content_length_median':float(np.median(lengths[ix,1]))}
 result['Ttrain_labels']=dict(Counter(r['label'] for r in rows(OUT/'judgments/Ttrain/target_train_reviewed.jsonl')));result['diagnostic_only_no_retraining_selection']=True;dump(OUT/'pair_source_diagnostics.json',result)
if __name__=='__main__':main()
