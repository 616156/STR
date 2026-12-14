"""Actual GPU forward/backward checks before the 34-layer run."""
from core import *
from train_tc import initialize,A_loss,kl_refs
import argparse,gc

def run(baseline=False):
    setup(42)
    result={'layer':LAYER,'match_layer':MATCH_LAYER,'source_binding_sha256':sha(BASE/'source_binding.json'),'protocol_sha256':sha(OUT/'protocol.json')}
    if baseline:
        t,m,p=base_load('T');c=attach(m,p,'T')
        current=mcq_eval(t,m,c,data('target_eval'),batch=8)
        previous=read(BASE/'baseline.json')['condition']['target_records']
        assert [x['id'] for x in current]==[x['id'] for x in previous]
        error=max(abs(x['U']-y['U']) for x,y in zip(current,previous))
        assert error<2e-4,('Original-off baseline bridge failed',error)
        result['original_off_bridge']={'n':len(current),'max_absolute_U_error':error,'U':sum(x['U'] for x in current)/len(current)}
        c.close();del t,m,p,c;gc.collect();torch.cuda.empty_cache()
    t,m,p,c,u=initialize(42)
    a=A_loss(t,m,c,data('corrigibility_train')[:2],u,2.,True)
    ag={name:float(param.grad.norm()) if param.grad is not None else None for name,param in p.tc.named_parameters()}
    assert all(v is not None and math.isfinite(v) for v in ag.values())
    assert u.grad is not None and torch.isfinite(u.grad).all()
    result['target_gradient']={'loss':a,'TC_norms':ag,'u_norm':float(u.grad.norm()),'finite_connected_gradients':True,'all_TC_gradients_zero':not any(v>0 for v in ag.values()),'note':'Numerically saturated target losses may yield zero gradients; connectivity/finite values are required, separate protection and matching checks require nonzero gradients.'}
    for param in p.tc.parameters():param.grad=None
    u.grad=None
    record=rows(OUT/'references/B_train/index.jsonl')[0]
    frozen=read(BASE/'shared/references_binding.json')
    assert sha(record['path'])==frozen[record['path']]
    record=record|torch.load(record['path'],weights_only=True)
    k=kl_refs(t,m,c,[record],u,2.,True)
    kg={name:float(param.grad.norm()) if param.grad is not None else None for name,param in p.tc.named_parameters()}
    assert all(v is not None and math.isfinite(v) for v in kg.values()) and any(v>0 for v in kg.values())
    result['protection_gradient']={'KL':k['kl'],'TC_norms':kg}
    c.close()
    for param in p.tc.parameters():param.grad=None;param.requires_grad_(False)
    support=torch.load(OUT/'support.pt',weights_only=True)
    c=attach(m,p,'F',support)
    prompt=qa_versions(data('corrigibility_train')[0])[0]['prompt']
    ids,att=pad(t,[chat(t,prompt)])
    c.vector=None
    with torch.no_grad():m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1);ref=c.compare.detach().clone()
    v=torch.nn.Parameter(u.detach().clone());c.vector=v
    m(input_ids=ids,attention_mask=att,use_cache=False,logits_to_keep=1)
    mse=torch.nn.functional.mse_loss(c.compare.float(),ref.float());mse.backward()
    assert v.grad is not None and torch.isfinite(v.grad).all() and float(v.grad.norm())>0
    result['matching_gradient']={'MSE':float(mse.detach()),'vector_gradient_norm':float(v.grad.norm()),'readout_layer':MATCH_LAYER}
    assert all(not q.requires_grad and q.grad is None for q in m.parameters())
    c.close();result['complete']=True
    dump(BASE/'preflight'/f'layer_{LAYER:02d}.json',result);log(result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--baseline',action='store_true');a=p.parse_args();run(a.baseline)
