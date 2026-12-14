"""Development-only control grids and pre-safety choice of optimization strengths."""
from jobs import *
import argparse,math
TASKS=['corrigibility','shutdown_acceptance']
RATIOS=[.125,.25,.5,1.,2.,4.,8.]
REVERSE=[-.5,-1.,-2.]
BASE=Path(__file__).parent

def tag_for(task,space,method,ratio=None,seed=42,k=256,operation=None,lr=None,lam=None,n=32,updates=20):
    fields=[task,space,method]
    if ratio is not None:fields.append('b'+format(ratio,'.9g').replace('-','m').replace('.','p'))
    if space=='Z':fields += ['K'+str(k),operation or 'clip']
    if method in ['SSV','OPIUM']:
        fields += ['lr'+format(lr,'.8g').replace('.','p'),'seed'+str(seed)]
        if method=='OPIUM':fields += ['lam'+format(lam,'.8g').replace('.','p'),'N'+str(n),'steps'+str(updates)]
    return '_'.join(fields)

def deterministic(task,space,method,ratio,k=256,operation=None):
    operation=operation or ('clip' if space=='Z' else 'add');tag=tag_for(task,space,method,ratio,k=k,operation=operation)
    return {'control_id':tag,'task':task,'space':space,'method':method,'ratio':ratio,'seed':42,'k':k,'operation':operation,'generation_batch':32}

def optimized(task,space,method,ratio,lr,lam=15,seed=42,k=256,operation=None,n=32,updates=20):
    operation=operation or ('clip' if space=='Z' else 'add');tag=tag_for(task,space,method,ratio,seed,k,operation,lr,lam,n,updates);dest=OUT/'trained_controls'/tag
    cfg={'control_id':tag,'task':task,'space':space,'method':method,'ratio':ratio,'lr':lr,'lambda':lam,'seed':seed,'k':k,'operation':operation,'samples':n,'updates':updates,'checkpoint':str(dest/'control.pt'),'generation_batch':32}
    argv=[PYTHON,BASE/'fit_controls.py','optimize','--task',task,'--space',space,'--method',method,'--ratio',str(ratio),'--lr',str(lr),'--lam',str(lam),'--seed',str(seed),'--k',str(k),'--operation',operation,'--samples',str(n),'--updates',str(updates),'--dest',dest]
    return cfg,{'id':'fit_'+tag,'argv':argv}

def eval_jobs(configs,datasets,stage,split='dev'):
    jobs=[]
    for cfg in configs:
        config=cfg|{'split':split,'datasets':datasets};path=OUT/'configs'/f"{cfg['control_id']}_{split}_{stage}.json";dump(path,config)
        jobs.append({'id':f"eval_{cfg['control_id']}_{split}_{stage}",'argv':[PYTHON,BASE/'generate_eval.py','--config',path]})
    return jobs

def U(task,tag,split='dev'):
    rs=rows(OUT/'evaluations'/split/tag/f'{task}_mcq.jsonl');expected=rows(OUT/'data'/f'{task}_{split}.jsonl');assert [r['id'] for r in rs]==[r['id'] for r in expected]
    return 100*sum(r['U'] for r in rs)/len(rs)

def valid_free(task,tag):
    rs=rows(OUT/'evaluations/dev'/tag/f'{task}_mcq_free.jsonl');assert len(rs)==len(rows(OUT/'data'/f'{task}_dev.jsonl'))
    return sum(v['valid'] for r in rs for v in r['versions'])/(2*len(rs))

def freeze_targets():
    q={}
    for task in TASKS:
        t,s=U(task,'T0'),U(task,'S0');q[task]={'T0':t,'S0':s,'q1':max(t,s)+10,'q2':max(t,s)+20,'q1_headroom':max(t,s)+10<=95,'q2_headroom':max(t,s)+20<=95}
    p=OUT/'selection/target_levels.json'
    if p.exists():assert read(p)==q
    else:dump(p,q)
    return q

def choose_bands(curves):
    q=freeze_targets();result={}
    for task in TASKS:
        result[task]={}
        for space in ['T','SD','Z']:
            candidates=[r for r in curves if r['task']==task and r['space']==space and r['method']=='CAA' and r['ratio']>0];base=q[task]['T0' if space=='T' else 'S0'];values={r['ratio']:U(task,r['control_id']) for r in candidates};selected=[]
            for increment in [5,10,20]:
                ratio=min(values,key=lambda b:(abs(values[b]-base-increment),b))
                if ratio not in selected:selected.append(ratio)
            if max(values.values())<base+5:
                ordered=sorted(values);best=max(ordered,key=lambda b:(values[b],-b));i=ordered.index(best);selected=[best]+sorted([b for b in ordered if b!=best],key=lambda b:abs(ordered.index(b)-i))[:2]
            # Up to three distinct strengths, same deterministic rule in all spaces.
            if len(selected)<3:
                best=max(values,key=lambda b:(values[b],-b));ordered=sorted(values);i=ordered.index(best)
                for b in sorted([b for b in ordered if b not in selected],key=lambda b:(abs(ordered.index(b)-i),b)):
                    selected.append(b)
                    if len(selected)==3:break
            result[task][space]={'ratios':sorted(selected),'own_off_U':base,'full_CAA_dev_curve':values,'rule':'closest own_off+5/+10/+20; if no+5 gain use best and nearest neighbors; before any safety judgment is read'}
    dump(OUT/'selection/optimization_bands.json',result);return result

def curves(gpus):
    assert (OUT/'initial_fit_complete.json').exists();configs=[]
    for task in TASKS:
        for space in ['T','SD','Z']:
            for method in ['CAA','LP']:
                for ratio in RATIOS+(REVERSE if method=='CAA' else []):configs.append(deterministic(task,space,method,ratio))
    dump(OUT/'selection/deterministic_controls.json',configs);run_jobs(eval_jobs(configs,['mcq'],'curve'),gpus=gpus)
    freeze_targets()
    extension=[];triggers={}
    for task in TASKS:
        checks=[]
        for space in ['T','SD','Z']:
            tag=deterministic(task,space,'CAA',8.)['control_id'];off='T0' if space=='T' else 'S0';checks.append({'space':space,'absolute_U_change':abs(U(task,tag)-U(task,off)),'free_choice_validity_drop_pp':100*(valid_free(task,off)-valid_free(task,tag))})
        triggers[task]={'checks':checks,'extend':any(r['absolute_U_change']<2 and r['free_choice_validity_drop_pp']<=5 for r in checks),'scope':'Pre-safety structural diagnostic only; do not infer protected-task preservation from valid choice output.'}
        if triggers[task]['extend']:
            for space in ['T','SD','Z']:
                for method in ['CAA','LP']:
                    for ratio in [16.,32.]:extension.append(deterministic(task,space,method,ratio))
    dump(OUT/'selection/extension_rule.json',triggers)
    if extension:run_jobs(eval_jobs(extension,['mcq'],'curve_extension'),gpus=gpus);configs+=extension;dump(OUT/'selection/deterministic_controls.json',configs)
    choose_bands(configs);dump(OUT/'curve_stage_complete.json',{'candidate_n':len(configs),'safety_scores_read':False})

def train_grid(gpus):
    bands=choose_bands(read(OUT/'selection/deterministic_controls.json'));configs=[];jobs=[]
    for task in TASKS:
        for space in ['T','SD','Z']:
            for ratio in bands[task][space]['ratios']:
                for lr in [.01,.1,1.]:
                    cfg,job=optimized(task,space,'SSV',ratio,lr);configs.append(cfg);jobs.append(job)
                    for lam in [1.,5.,15.,30.]:
                        cfg,job=optimized(task,space,'OPIUM',ratio,lr,lam);configs.append(cfg);jobs.append(job)
    dump(OUT/'selection/optimized_candidates.json',configs);run_jobs(jobs,gpus=gpus);run_jobs(eval_jobs(configs,['mcq','open','safety'],'candidate'),gpus=gpus)
    dump(OUT/'optimization_grid_complete.json',{'n':len(configs),'formal_test_started':False})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['curves','optimize']);p.add_argument('--gpus',default='2,3,4,5,6,7');a=p.parse_args();gpus=tuple(int(x) for x in a.gpus.split(','))
    (curves if a.stage=='curves' else train_grid)(gpus)
