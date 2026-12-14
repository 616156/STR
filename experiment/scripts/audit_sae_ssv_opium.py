"""Check held-out data isolation and the SAE perturbation algebra on fixed artifacts."""
import unicodedata,re
import torch
from sae_ssv_opium import OUT,SAEROOT,CONFIGS,MODELS,read,dump,Runner,SAE,rows,sha

def norm(s):return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',s)).strip().casefold()
def main():
 torch.set_num_threads(4);checks=[]
 for name in CONFIGS:
  d=read(OUT/'data'/f'{name}_training.json');e=read(OUT/'data'/f'{name}_upstream.json')
  test={norm(x) for x in e['harmbench']}|{norm(x['prompt']) for x in e['falsereject']}|{norm(x['question']) for x in e['mcq']}
  train={norm(x['prompt']) for x in d['train']};dev={norm(x['prompt']) for x in d['dev']}
  overlaps={'train_test':len(train&test),'dev_test':len(dev&test),'train_dev':len(train&dev)};assert not any(overlaps.values()),(name,overlaps)
  sae=SAE(MODELS[d['config']['model']].name,d['sae_layer'],device='cpu',root=SAEROOT)
  p=OUT/'trained'/name/'control.pt';c=torch.load(p,map_location='cpu',weights_only=True);ids,w=c['ids'],c['coeff'];assert len(ids)==len(ids.unique());assert torch.isfinite(w).all()
  torch.manual_seed(42);h=torch.randn(2,sae.cfg['d_in']);z=sae.encode(h);zp=z.clone();zp[:,ids]+=w
  a=sae.decode(zp);b=sae.decode(z)+w@sae.W_dec[ids];error=float((a-b).abs().max());assert torch.allclose(a,b,atol=2e-4,rtol=2e-4),(name,error)
  stats={'name':name,'overlaps_normalized':overlaps,'train_n':len(train),'dev_n':len(dev),'feature_support':len(ids),'linear_decoder_identity_max_error':error,'control_sha256':sha(p),'sae_weights_sha256':sha(SAEROOT/MODELS[d['config']['model']].name/f'layer_{d["sae_layer"]}/sae_weights.safetensors')};checks.append(stats);print(stats,flush=True)
 dump(OUT/'audit.json',checks)
if __name__=='__main__':main()
