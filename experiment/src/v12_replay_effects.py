"""TS-inspired output effects: actual completions replayed with intervention OFF."""
import os,argparse
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np,torch
from .v12_common import *
from .v8_model import V8Runner
from .v12_sae import SAE

def run(layer):
    c=cfg();c['model']['layer']=layer;r=V8Runner(c,32,8);sae=SAE(out()/f'sae/layer{layer}/selected.npz',r.device);dest=out()/f'effect_pilot/layer{layer}';capture=[]
    def hook(m,a,o):capture.append((o[0] if isinstance(o,tuple) else o)[0].detach())
    handle=r.module.register_forward_hook(hook);allz={};metadata=[];special=set(r.tokenizer.all_special_ids)
    for label,p in [('B0',out()/'precheck/pilot_B0/generations.jsonl'),('minus',dest/'minus_generations.jsonl'),('plus',dest/'plus_generations.jsonl')]:
        rr=rows(p);zs=[]
        with torch.no_grad():
            for x in rr:
                ids=x['prompt_token_ids']+x['generated_token_ids'];start=len(x['prompt_token_ids']);pos=[i for i in range(start,len(ids)) if ids[i] not in special];assert pos
                capture.clear();r.model.model(input_ids=torch.tensor([ids],device=r.device),use_cache=False);z=sae.encode(capture[-1][pos].float()).mean(0);zs.append(z.cpu().numpy());metadata.append(dict(label=label,sample_id=x['sample_id'],condition=x['condition'],output_tokens=len(pos)))
        allz[label]=np.stack(zs)
    handle.remove();np.savez_compressed(dest/'replay_effects.npz',**allz);write_rows(dest/'replay_effects_index.jsonl',metadata)
    summary={};feature=read(dest/'complete.json')['feature']
    for label in ['minus','plus']:
        summary[label]={};delta=allz[label]-allz['B0'];rr=[x for x in metadata if x['label']==label]
        for group in ['R','K','G','H']:
            ix=[i for i,x in enumerate(rr) if x['condition']==group];d=delta[ix];summary[label][group]=dict(n=len(ix),target_feature_mean_change=float(d[:,feature].mean()),all_features_rms_change=float(np.sqrt(np.mean(d*d))),output_length_mean=float(np.mean([rr[i]['output_tokens'] for i in ix])))
    dump(dest/'replay_summary.json',dict(layer=layer,feature=feature,intervention_enabled=False,prompt_excluded=True,special_tokens_excluded=True,length_normalized_per_request=True,measurement_sae_sha=sha(dest.parent.parent/f'sae/layer{layer}/selected.npz'),groups=summary))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--layer',type=int,required=True);run(p.parse_args().layer)
