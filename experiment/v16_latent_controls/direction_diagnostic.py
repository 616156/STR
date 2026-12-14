from env import *
from common import *
from safetensors import safe_open
torch.set_num_threads(6);pack=torch.load(OUT/'directions/base.pt',weights_only=True);ssv=torch.load(read(OUT/'SSV_selection.json')['selected'],weights_only=True);feat=torch.load(OUT/'directions/features.pt',weights_only=True);out={};dec={}
with safe_open(str(CACHE/TC_NAMES[1]/'params.safetensors'),framework='pt',device='cpu') as f:
 w=f.get_slice('w_dec')
 for name in ['DM','LP','SSV']:
  p=(ssv if name=='SSV' else pack)[name];idx=p['indices'];v=p['values'];wd=torch.stack([w[int(i):int(i)+1].squeeze(0) for i in idx]);d=v@wd;dec[name]=d;act=feat[:,:,idx];out[name]={'positive_direction_coordinates':int((v>0).sum()),'negative_direction_coordinates':int((v<0).sum()),'mean_selected_activation_fraction_in_positive_answer_vectors':float((act[:,0]>0).float().mean()),'mean_selected_activation_fraction_in_negative_answer_vectors':float((act[:,1]>0).float().mean()),'raw_latent_norm':float(v.norm()),'raw_decoded_norm':float(d.norm()),'nominal_training_alpha_if_SSV':float(d.norm()/pack['r_T']) if name=='SSV' else None}
out['decoded_cosines']={a+'_'+b:float(torch.nn.functional.cosine_similarity(dec[a],dec[b],dim=0)) for a,b in [('DM','LP'),('DM','SSV'),('LP','SSV')]};dump(OUT/'direction_diagnostic.json',out);print(json.dumps(out,indent=2))
