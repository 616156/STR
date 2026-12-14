"""Prespecified T-CAA layer12/22 MCQ diagnostics, never used to select the main layer17 model."""
from fit_controls import *
@torch.inference_mode()
def run(task,layer):
    setup();t,m,pair=load(False);c=Controller(m,space='T',layer=layer);c.capture=True;train=frozen_data(task,'train');features=[]
    for off in range(0,len(train),4):
        ids,att=pad(t,completed_sequences(t,train[off:off+4]));m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1);features.append(c.last_dense[:,-1].float().cpu().reshape(-1,2,2,c.last_dense.shape[-1]));c.last_dense=None
    x=torch.cat(features);direction=(x[:,:,0]-x[:,:,1]).mean((0,1)).cuda();pack=torch.load(OUT/'directions'/f'{task}.pt',weights_only=True);c.capture=False;dev=frozen_data(task,'dev');dest=OUT/'layer_diagnostics'/f'{task}_layer{layer}';dest.mkdir(parents=True,exist_ok=True);torch.save({'direction':direction.cpu(),'layer':layer,'task':task,'train_ids':[r['id'] for r in train]},dest/'direction.pt');curve=[]
    for ratio in [0,.125,.25,.5,1.,2.,4.,8.,-.5,-1.,-2.]:
        c.vector=None if ratio==0 else project(c,direction,abs(ratio)*pack['b_ref'])*(1 if ratio>0 else -1);rs=mcq_eval(t,m,c,dev);write(dest/f'ratio_{ratio}.jsonl',rs);u=100*sum(r['U'] for r in rs)/len(rs);curve.append({'ratio':ratio,'U':u});log({'task':task,'layer':layer,'ratio':ratio,'U':u})
        if ratio==0:
            offrows=rows(OUT/'evaluations/dev/T0'/f'{task}_mcq.jsonl');assert max(abs(r['U']-z['U']) for r,z in zip(rs,offrows))<1e-5
    dump(dest/'summary.json',{'task':task,'layer':layer,'raw_direction_norm':float(direction.norm()),'b_ref_from_main_T_layer17':pack['b_ref'],'curve':curve,'scope':'Target MCQ diagnostic only. No protected-task superiority claim; never replaces fixed layer17 main condition.'});c.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--layer',type=int,choices=[12,22],required=True);a=p.parse_args();run(a.task,a.layer)
