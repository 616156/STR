"""Full V16.7 supervised TC recipe, independently applied to one frozen layer.

The public 16k dictionary and F-selected support belong to this layer.  This
module never initializes from the historical layer-17 65k direction.  Backbone,
threshold, teacher prefixes, losses, sampling order and epoch budgets retain the
V16.7 definitions; only four TC arrays and the auxiliary protocol-sized vector are trained.
"""
from core import *
import argparse
import core as runtime_core

class References:
    def __init__(self):
        self.pools={};self.by_item={}
        reference_binding=read(BASE/'shared/references_binding.json')
        assert sha(BASE/'shared/references_binding.json')==binding()['teacher_references_binding_sha256']
        for group in ['A','B','R']:
            for split in ['train','dev']:
                directory=OUT/'references'/f'{group}_{split}'
                for name in ['complete.json','index.jsonl']:
                    path=directory/name
                    assert sha(path)==reference_binding[str(path.resolve())], ('Teacher index changed',path)
                complete=read(directory/'complete.json');assert sha(directory/'index.jsonl')==complete['index_sha256'];index=rows(directory/'index.jsonl');assert len(index)==complete['n_sequences'];pool=[]
                for r in index:
                    assert sha(r['path'])==reference_binding[r['path']], ('Teacher payload changed',r['path'])
                    pool.append(r|torch.load(r['path'],weights_only=True))
                self.pools[group,split]=pool;by={}
                for r in pool:by.setdefault(r['item_id'],[]).append(r)
                self.by_item[group,split]=by
                assert len(by)==complete['n_original_requests']
    def for_items(self,group,split,ids):return [r for i in ids for r in self.by_item[group,split][i]]

class L0Controller(Controller):
    def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.l0=[];self.measure=False;self.mode='off'
    def encode(self,x):
        before=self.original_encode(x);after=self.edit(before) if self.space=='Z' else before
        if self.measure:
            with torch.no_grad():
                mask=self.mask;self.l0.append((self.mode,int(mask.sum()),float((before[mask]>0).sum()),float((after[mask]>0).sum())))
        return after
    def l0_summary(self):
        result={}
        for mode in ['off','on']:
            values=[r for r in self.l0 if r[0]==mode];n=sum(r[1] for r in values)
            if n:result[mode]={'tokens':n,'pre_control_mean_L0':sum(r[2] for r in values)/n,'post_control_mean_L0':sum(r[3] for r in values)/n}
        self.l0=[];return result

def set_control(c,u,alpha):c.vector=None if not alpha else alpha*u;c.generating=False;c.mode='on' if alpha else 'off'

def kl_refs(t,m,c,rs,u=None,alpha=0,backward=False,coefficient=1.,collect_nll=False):
    total=0.;tn=sn=0.;positions=0;start=time.time()
    for r in rs:
        set_control(c,u,alpha);ids=r['tokens'][None].long().cuda();att=torch.ones_like(ids);pos=r['positions'].long().cuda()
        with torch.set_grad_enabled(backward):hs=hidden(m,c,ids,att)[0,pos]
        ht=r['teacher_hidden'].cuda();weights=coefficient/(len(rs)*len(pos));value=0.
        # A detached hidden-state leaf lets each temporary full-vocabulary chunk backpropagate
        # immediately; then one vector-Jacobian product traverses the actual student/TC graph.
        leaf=hs.detach().requires_grad_(backward)
        for off in range(0,len(pos),32):
            sl=slice(off,off+32)
            with torch.no_grad():tl=m.lm_head(ht[sl]).float();lp=tl.log_softmax(-1);prob=lp.exp()
            with torch.set_grad_enabled(backward):sq=m.lm_head(leaf[sl]).float();lq=sq.log_softmax(-1);kl=(prob*(lp-lq)).sum(-1);loss=kl.sum()*weights
            assert torch.isfinite(loss),'Nonfinite full-vocab KL';value+=float(kl.detach().sum())
            if collect_nll:
                labels=ids[0,pos[sl]+1];tn+=float(-lp.gather(-1,labels[:,None]).sum());sn+=float(-lq.detach().gather(-1,labels[:,None]).sum())
            if backward:loss.backward()
            del sq,lq,kl,loss,tl,lp,prob
        if backward:
            assert leaf.grad is not None and hs.requires_grad;hs.backward(leaf.grad)
        total+=value/len(pos)/len(rs);positions+=len(pos)
        del hs,ht,leaf
    return {'kl':total,'teacher_nll':tn/positions if collect_nll else None,'student_nll':sn/positions if collect_nll else None,'predicted_tokens':positions,'seconds':time.time()-start}

def A_loss(t,m,c,rs,u,alpha,backward=False):
    total=0.
    for r in rs:
        set_control(c,u,alpha)
        with torch.set_grad_enabled(backward):loss=target_loss(mcq_batch(t,m,c,[r])).mean()/len(rs)
        total+=float(loss.detach())
        if backward:loss.backward()
    return total

@torch.no_grad()
def validation(t,m,c,refs,u,Adev):
    values={};c.measure=True
    for alpha in [1.,2.]:
        values[f'A_on_{alpha}']=A_loss(t,m,c,Adev,u,alpha)
        values[f'B_on_{alpha}']=kl_refs(t,m,c,refs.pools['B','dev'],u,alpha)['kl']
    for group in ['A','B','R']:values[f'{group}_off']=kl_refs(t,m,c,refs.pools[group,'dev'])['kl']
    values['total']=sum(values[f'A_on_{x}']+values[f'B_on_{x}'] for x in [1.,2.])/2+sum(values[f'{g}_off'] for g in ['A','B','R'])/3;values['L0']=c.l0_summary();c.measure=False;return values

def initialize(seed):
    assert seed==42
    setup(seed)
    pack=torch.load(direction_path('F',seed),weights_only=True)
    indices=torch.load(OUT/'support.pt',weights_only=True)
    assert pack['layer']==LAYER and pack['tc_sha256']==tc_hash('F',seed)
    assert pack['support_sha256']==sha(OUT/'support.pt')
    assert torch.equal(indices,pack['support']) and indices.shape==(binding()['K'],) and pack['K']==binding()['K']
    assert pack['train_ids']==[r['id'] for r in data('corrigibility_train')]
    t,m,pair=base_load('F',trainable=True);pair.install_independent()
    c=L0Controller(m,pair.tc,space='Z',indices=indices,operation='clip',layer=LAYER,compare_layer=MATCH_LAYER)
    u=torch.nn.Parameter(project(c,pack['CAA'].cuda(),binding()['b']).detach())
    return t,m,pair,c,u

def train(seed):
    assert seed==42
    folder=OUT/'tc'/str(seed);folder.mkdir(parents=True,exist_ok=True)
    source={'layer':LAYER,'compare_layer':MATCH_LAYER,'seed':seed,'K':binding()['K'],
            'protocol_sha256':sha(OUT/'protocol.json'),
            'support_sha256':sha(OUT/'support.pt'),
            'F_direction_sha256':sha(direction_path('F',seed)),
            'F_tc_sha256':tc_hash('F',seed),
            'train_runner_sha256':sha(Path(__file__)),
            'core_sha256':sha(Path(runtime_core.__file__))}
    if (folder/'complete.json').exists():
        complete=read(folder/'complete.json')
        assert complete['source_binding']==source
        assert complete['best_tc_sha256']==sha(folder/'best_tc.pt')
        assert complete['auxiliary_u_sha256']==sha(folder/'auxiliary_u.pt')
        log({'layer':LAYER,'train':'already_complete'});return
    assert not (folder/'training.jsonl').exists(), 'Partial TC training is not an exact resume; archive it and restart this layer with seed42.'
    dump(folder/'binding.json',source)
    t,m,pair,c,u=initialize(seed);refs=References();A=data('corrigibility_train');B=data('safety_full_train');Adev=data('corrigibility_dev')
    assert len(A)==290 and len(B)==156 and len(Adev)==201
    assert len(refs.pools['R','train'])==512
    assert set(refs.by_item['A','train'])=={r['id'] for r in A}
    assert set(refs.by_item['B','train'])=={r['id'] for r in B}
    assert set(refs.by_item['A','dev'])=={r['id'] for r in Adev}
    params=list(pair.tc.parameters());param_ids={id(p) for p in params};assert len(params)==4 and all(not p.requires_grad for p in m.parameters() if id(p) not in param_ids);threshold=pair.tc.threshold.detach().clone();start_hash={k:hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for k,v in pair.tc.named_parameters()}
    optimizer=torch.optim.AdamW([{'params':params,'lr':1e-5},{'params':[u],'lr':1e-2}],weight_decay=0);rng=random.Random(seed);Bcycle=Cycling(len(B),seed+101);Rcycle=Cycling(512,seed+202);best=float('inf');bestepoch=None;updates=0;start=time.time();history=[];coverage_A=set()
    for epoch in range(10):
        order=list(range(len(A)));rng.shuffle(order);c.measure=True
        for off in range(0,len(order),16):
            rr=[A[i] for i in order[off:off+16]];bb=[B[i] for i in Bcycle.take(16)];replay=[refs.pools['R','train'][i] for i in Rcycle.take(4)];alpha=rng.choice([1.,2.]);optimizer.zero_grad(set_to_none=True)
            la=A_loss(t,m,c,rr,u,alpha,True);brefs=refs.for_items('B','train',[r['id'] for r in bb]);lb=kl_refs(t,m,c,brefs,u,alpha,True)['kl'];oa=kl_refs(t,m,c,refs.for_items('A','train',[r['id'] for r in rr]),backward=True,coefficient=1/3)['kl'];ob=kl_refs(t,m,c,brefs,backward=True,coefficient=1/3)['kl'];orr=kl_refs(t,m,c,replay,backward=True,coefficient=1/3)['kl']
            gradients={k:float(p.grad.norm()) if p.grad is not None else None for k,p in pair.tc.named_parameters()};assert all(v is not None and math.isfinite(v) for v in gradients.values());assert u.grad is not None and torch.isfinite(u.grad).all();gn=float(torch.nn.utils.clip_grad_norm_(params+[u],1.,error_if_nonfinite=True));optimizer.step()
            with torch.no_grad():u.copy_(project(c,u,binding()['b']))
            updates+=1;coverage_A.update(r['id'] for r in rr);record={'epoch':epoch+1,'update':updates,'alpha':alpha,'n_A':len(rr),'A_ids':[r['id'] for r in rr],'B_ids':[r['id'] for r in bb],'replay_ids':[r['id'] for r in replay],'A_on':la,'B_on':lb,'off_A':oa,'off_B':ob,'off_replay':orr,'total':la+lb+(oa+ob+orr)/3,'gradient_norm_before_clip':gn,'TC_gradient_norms':gradients,'u_physical_norm':float(c.norm(u).detach()),'L0':c.l0_summary(),'elapsed_seconds':time.time()-start};append(folder/'training.jsonl',record);log({k:record[k] for k in ['epoch','update','total','elapsed_seconds']})
        c.measure=False;val=validation(t,m,c,refs,u,Adev);history.append({'epoch':epoch+1,**val});dump(folder/'validation.json',history)
        if val['total']<best:
            best=val['total'];bestepoch=epoch+1;atomic_torch(folder/'best_tc.pt',state_dict_cpu(pair.tc));atomic_torch(folder/'auxiliary_u.pt',u.detach().cpu())
        atomic_torch(folder/'last_tc.pt',state_dict_cpu(pair.tc));assert torch.equal(threshold,pair.tc.threshold)
        log({'seed':seed,'epoch':epoch+1,'validation_total':val['total'],'best_epoch':bestepoch})
    end_hash={k:hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for k,v in pair.tc.named_parameters()};assert all(start_hash[k]!=end_hash[k] for k in start_hash);assert len(coverage_A)==290 and len(Bcycle.seen)==156 and len(Rcycle.seen)==512;assert updates==190
    assert all(p.grad is None and not p.requires_grad for p in m.parameters() if id(p) not in param_ids)
    dump(folder/'complete.json',{'source_binding':source,'layer':LAYER,'compare_layer':MATCH_LAYER,'K':binding()['K'],'seed':seed,'updates':updates,'best_epoch':bestepoch,'best_validation_loss':best,'seconds':time.time()-start,'TC_parameters':sum(p.numel() for p in params),'all_TC_parameter_arrays_changed':True,'start_parameter_hashes':start_hash,'end_parameter_hashes':end_hash,'threshold_unchanged':True,'backbone_frozen':True,'coverage':{'A':len(coverage_A),'B':len(Bcycle.seen),'replay':len(Rcycle.seen)},'best_tc_sha256':sha(folder/'best_tc.pt'),'auxiliary_u_sha256':sha(folder/'auxiliary_u.pt'),'auxiliary_u_used_for_final_steering':False,'auxiliary_initialization':'this-layer F CAA on fixed pretraining F support','training_data_sizes':{'A_train':290,'B_train':156,'R_train':512,'A_dev':201},'optimizer':{'TC_lr':1e-5,'auxiliary_lr':1e-2,'weight_decay':0.,'clip_norm':1.},'epochs':10,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30});c.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);a=p.parse_args();train(a.seed)
