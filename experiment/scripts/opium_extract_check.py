"""Check whether released CAA artifacts are reproducible with current extraction code."""
import argparse,json,torch
from opium_reproduce import OUT,UP,load_model,config,dump,sha,log
from opium.extraction import extract_contrastive_vectors,load_json,BEHAVIOR_SPECS
from opium.vectors import load_vector
p=argparse.ArgumentParser();p.add_argument('--name',choices=['qwen_external','llama_external'],required=True);a=p.parse_args()
c=config(a.name);model,tok,mid,sys=load_model(c['model']);spec=BEHAVIOR_SPECS[c['behavior']];data=load_json(spec.generate_path)
new=extract_contrastive_vectors(model,tok,data,[c['injection_layer']],behavior=c['behavior'],batch_size=32)[0].float()
old=load_vector(str(UP/c['base_vector_path']),c['injection_layer'])
p=OUT/'diagnostics';p.mkdir(exist_ok=True);torch.save(new,p/f'{a.name}_reextracted.pt')
z={'name':a.name,'examples':len(data),'source_data_sha256':sha(spec.generate_path),'cosine':torch.nn.functional.cosine_similarity(new,old,dim=0).item(),'released_norm':old.norm().item(),'reextracted_norm':new.norm().item(),'relative_l2_error':((new-old).norm()/old.norm()).item()}
dump(p/f'{a.name}_extraction.json',z);print(json.dumps(z))
