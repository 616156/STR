"""Evaluate an already-trained endpoint; no additional optimization or test access."""
from common import *
from fit_student import evaluate
setup();model=load_model();p=OUT/'single_k128/final.pt';rep=Replacement(model,[12],128,p);dev=torch.load(OUT/'data/structure_dev.pt',weights_only=True);v=evaluate(model,rep,dev);dump(OUT/'single_k128/final_full_dev.json',{'checkpoint':str(p),'dev':v,'reason':'lowest-KL candidate failed behavior gate; assess existing final endpoint before deciding P0 failure; no new training config'});log(v)
