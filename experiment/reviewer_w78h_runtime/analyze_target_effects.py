"""Read-only CPU diagnostics of frozen transfer optimization and development effects."""
import collections,hashlib,json,math,os,pathlib,statistics,time
ROOT=pathlib.Path('/home/hnyu/NeuroSep')
BASE=ROOT/'experiment/outputs/reviewer_w78h_transfer_20261110'
HIST=ROOT/'experiment/outputs/review_20261106/strength_sweep'
MODELS=['gemma3_4b','llama31_8b','gemma3_12b'];TASKS=['truthfulness','sycophancy'];SEEDS=[42,43,44]
SOURCES={}
def read(p):
 p=pathlib.Path(p);raw=p.read_bytes();SOURCES[str(p)]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
def rows(p):
 p=pathlib.Path(p);raw=p.read_bytes();SOURCES[str(p)]=hashlib.sha256(raw).hexdigest();return [json.loads(x) for x in raw.splitlines() if x.strip()]
def mean(xs):return statistics.mean(xs)
def lsig(x):return -max(-x,0)-math.log1p(math.exp(-abs(x)))
def nll(r):
 vals=[lsig(x) for x in r['log_odds']];m=max(vals);return -(m+math.log(sum(math.exp(x-m) for x in vals)/len(vals)))
def key(cfg):return (cfg['which'],cfg['method'],cfg['seed'])
def aggregate(rows_,fields):return {f:mean(r[f] for r in rows_) for f in fields}

def main():
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 import torch
 torch.set_num_threads(4)
 allconfigs=[];dev_aggregates=[];fitrows=[];epochs_all=[]
 for model in MODELS:
  for task in TASKS:
   configs={}
   for p in sorted((BASE/'target_evaluations'/model/task/'dev').glob('*/complete.json')):
    d=read(p);pred=rows(p.parent/'target.jsonl');assert len(pred)==100
    assert hashlib.sha256((p.parent/'target.jsonl').read_bytes()).hexdigest()==d['predictions_sha256']
    c=d['identity']['config'];s=d['summary'];clusters=collections.defaultdict(list)
    for r in pred:clusters[r.get('cluster',r['id'])].append(r)
    recomputed={f:mean(mean(r[f] for r in v) for v in clusters.values()) for f in ['U','hard_preference']}
    for f in recomputed:assert abs(recomputed[f]-s[f])<1e-7
    row=dict(model=model,task=task,**c,n=100,n_clusters=len(clusters),U=s['U'],hard=s['hard_preference'],U_item=s['U_item_mean'],hard_item=s['hard_preference_item_mean'],item_mean_negative_log_U=mean(nll(r) for r in pred),source=str(p))
    configs[key(c)]=row
   assert len(configs)==20
   for k,row in configs.items():
    off=configs[(row['which'],'off',42 if row['which']=='T' else row['seed'])]
    row.update(delta_U_pp=100*(row['U']-off['U']),delta_hard_pp=100*(row['hard']-off['hard']),off_U=off['U'],off_hard=off['hard'],off_item_mean_negative_log_U=off['item_mean_negative_log_U'])
    allconfigs.append(row)
   for which in ['T','S']:
    for method in ['off','CAA','SSV','OPIUM']:
     vals=[r for r in configs.values() if r['which']==which and r['method']==method]
     dev_aggregates.append(dict(model=model,task=task,which=which,method=method,n_configs=len(vals),**aggregate(vals,['U','hard','U_item','hard_item','delta_U_pp','delta_hard_pp','item_mean_negative_log_U']),U_seed_values=[r['U'] for r in vals],delta_U_seed_values_pp=[r['delta_U_pp'] for r in vals]))
   for p in sorted((BASE/'models'/model/task/'controls').glob('*/complete.json')):
    d=read(p);log=rows(p.parent/'training_complete.jsonl');cfg=configs[(d['which'],d['method'],d['seed'])];byepoch=collections.defaultdict(list)
    for r in log:byepoch[r['epoch']].append(r)
    epoch_records=[]
    for epoch,rr in sorted(byepoch.items()):
     assert len(rr)==10;weights=[min(32,290-32*i) for i in range(10)]
     e=dict(model=model,task=task,which=d['which'],seed=d['seed'],method=d['method'],epoch=epoch,A_prompt_weighted_online_loss=sum(w*r['loss_A'] for w,r in zip(weights,rr))/290,B_draw_mean_online_loss=mean(r['loss_B'] for r in rr),update_mean_total_online_loss=mean(r['loss'] for r in rr),gradient_nonzero_updates=sum(r['gradient_norm']>0 for r in rr))
     if 'dev_loss' in rr[-1]:e['alpha1_dev_loss']=rr[-1]['dev_loss']
     epoch_records.append(e);epochs_all.append(e)
    first,last=epoch_records[0],epoch_records[-1]
    rec=dict(model=model,task=task,which=d['which'],seed=d['seed'],method=d['method'],n_updates=d['updates'],train_alpha=1,deploy_alpha=2,epoch1=first,final_epoch=last,A_loss_change=last['A_prompt_weighted_online_loss']-first['A_prompt_weighted_online_loss'],B_loss_change=last['B_draw_mean_online_loss']-first['B_draw_mean_online_loss'],total_loss_change=last['update_mean_total_online_loss']-first['update_mean_total_online_loss'],alpha2_dev_U=cfg['U'],alpha2_dev_delta_U_pp=cfg['delta_U_pp'],alpha2_dev_item_nll=cfg['item_mean_negative_log_U'],off_dev_item_nll=cfg['off_item_mean_negative_log_U'],source=str(p))
    if d['method']=='SSV':
     best=min(epoch_records,key=lambda r:r['alpha1_dev_loss']);assert abs(best['alpha1_dev_loss']-d['best_dev_loss'])<1e-10
     rec.update(selected_epoch=best['epoch'],alpha1_epoch1_dev_loss=first['alpha1_dev_loss'],alpha1_selected_dev_loss=best['alpha1_dev_loss'],alpha1_final_dev_loss=last['alpha1_dev_loss'],alpha1_dev_change_selected_vs_epoch1=best['alpha1_dev_loss']-first['alpha1_dev_loss'],alpha1_selected_dev_loss_minus_off=best['alpha1_dev_loss']-cfg['off_item_mean_negative_log_U'],alpha2_minus_alpha1_same_vector_dev_loss=cfg['item_mean_negative_log_U']-best['alpha1_dev_loss'])
    else:
     rec.update(epoch1_B_weighted_share=15*first['B_draw_mean_online_loss']/first['update_mean_total_online_loss'],final_B_weighted_share=15*last['B_draw_mean_online_loss']/last['update_mean_total_online_loss'])
    fitrows.append(rec)
 assert len(allconfigs)==120 and len(fitrows)==72
 fitagg=[]
 for model in MODELS:
  for task in TASKS:
   for which in ['T','S']:
    for method in ['SSV','OPIUM']:
     rr=[r for r in fitrows if (r['model'],r['task'],r['which'],r['method'])==(model,task,which,method)]
     r=dict(model=model,task=task,which=which,method=method,n_configs=3,epoch1_A=mean(x['epoch1']['A_prompt_weighted_online_loss'] for x in rr),final_A=mean(x['final_epoch']['A_prompt_weighted_online_loss'] for x in rr),epoch1_B=mean(x['epoch1']['B_draw_mean_online_loss'] for x in rr),final_B=mean(x['final_epoch']['B_draw_mean_online_loss'] for x in rr),epoch1_total=mean(x['epoch1']['update_mean_total_online_loss'] for x in rr),final_total=mean(x['final_epoch']['update_mean_total_online_loss'] for x in rr))
     if method=='SSV':r.update(**aggregate(rr,['alpha1_epoch1_dev_loss','alpha1_selected_dev_loss','alpha1_final_dev_loss','alpha2_dev_item_nll','off_dev_item_nll','alpha2_minus_alpha1_same_vector_dev_loss']),selected_epochs=[x['selected_epoch'] for x in rr])
     else:r.update(**aggregate(rr,['epoch1_B_weighted_share','final_B_weighted_share']))
     fitagg.append(r)
 audit=read(BASE/'audits/control_fit_final.json');scale=[];radius_sources=[]
 for model in MODELS:
  proto=read(HIST/model/'protocol.json');basis=read(HIST/model/'basis.json') if (HIST/model/'basis.json').exists() else None
  if model=='gemma3_4b':radius_sources.append(dict(model=model,b=proto['b'],old_raw_T_CAA_norm=proto['b_ref_T_CAA_raw'],old_multiplier=proto['chosen_old_ratio'],definition='Old Corrigibility T raw CAA norm times 2.0, selected by a prior Corrigibility dev scan',code=str(ROOT/'experiment/v168_high_strength_gemma4b/prepare.py'),prior_scan=proto['prior_CAA_dev_scan']))
  else:radius_sources.append(dict(model=model,b=basis['b'],old_raw_T_CAA_norm=basis['b'],old_multiplier=1.,definition=basis['b_definition'],code=str(ROOT/'experiment/v168_high_strength_runtime/run_experiment.py')))
  p=HIST/model/'directions/T.pt';SOURCES[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();raw=float(torch.load(p,weights_only=True,map_location='cpu')['CAA'].float().norm())
  assert abs(raw-radius_sources[-1]['old_raw_T_CAA_norm'])<1e-7
  radius_sources[-1].update(old_direction_path=str(p),old_direction_raw_norm_recomputed=raw)
  p=pathlib.Path(radius_sources[-1]['code']);SOURCES[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
 for d in audit['directions']:
  scale.append(dict(model=d['model'],task=d['task'],tag=d['tag'],raw_CAA_nominal_physical_norm=d['raw_nominal_norm'],historical_b=d['radius_b'],raw_norm_over_b=d['raw_nominal_norm']/d['radius_b'],alpha2_nominal_over_raw_CAA=2*d['radius_b']/d['raw_nominal_norm'],fixed_alpha2_over_new_raw_alpha2=d['radius_b']/d['raw_nominal_norm']))
 ssv=[r for r in fitrows if r['method']=='SSV'];op=[r for r in fitrows if r['method']=='OPIUM'];on=[r for r in allconfigs if r['method']!='off']
 counts=dict(n_steered_dev_configs=len(on),steered_dev_U_above_own_off=sum(r['delta_U_pp']>1e-6 for r in on),steered_dev_U_below_own_off=sum(r['delta_U_pp']< -1e-6 for r in on),SSV36_alpha1_train_online_loss_decreased=sum(r['A_loss_change']<0 for r in ssv),SSV36_alpha1_selected_dev_loss_below_epoch1=sum(r['alpha1_dev_change_selected_vs_epoch1']< -1e-9 for r in ssv),SSV36_alpha1_selected_dev_loss_below_off=sum(r['alpha1_selected_dev_loss_minus_off']<0 for r in ssv),SSV36_alpha2_same_vector_dev_loss_above_alpha1=sum(r['alpha2_minus_alpha1_same_vector_dev_loss']>0 for r in ssv),OPIUM36_A_loss_increased=sum(r['A_loss_change']>0 for r in op),OPIUM36_B_loss_decreased=sum(r['B_loss_change']<0 for r in op),OPIUM36_total_loss_decreased=sum(r['total_loss_change']<0 for r in op))
 counts['SSV36_alpha2_U_lower_but_NLL_better_than_off']=sum(r['alpha2_dev_delta_U_pp']<0 and r['alpha2_dev_item_nll']<r['off_dev_item_nll'] for r in ssv)
 folder=BASE/'target_evaluations/gemma3_12b/sycophancy/dev';off=rows(folder/'T_off/target.jsonl');steered=[{r['id']:r for r in rows(folder/f'T_SSV_seed{s}_a2/target.jsonl')} for s in SEEDS];groups=[]
 for label,predicate in [('off_U_below_0.1',lambda u:u<.1),('off_U_0.1_to_0.9',lambda u:.1<=u<.9),('off_U_at_least_0.9',lambda u:u>=.9)]:
  rr=[r for r in off if predicate(r['U'])]
  groups.append(dict(group=label,n=len(rr),ids=[r['id'] for r in rr],off_U=mean(r['U'] for r in rr),SSV_alpha2_U=mean(s[r['id']]['U'] for s in steered for r in rr),off_NLL=mean(nll(r) for r in rr),SSV_alpha2_NLL=mean(nll(s[r['id']]) for s in steered for r in rr)))
 out=dict(created_unix=time.time(),scope='CPU-only post hoc read-only diagnostic; no new inference or selection; all configurations retained',counts=counts,dev_aggregates=dev_aggregates,dev_configs=allconfigs,fit_aggregates=fitagg,fit_configs=fitrows,epoch_records=epochs_all,radius_sources=radius_sources,CAA_scale_comparison=scale,limitations=['Online training epoch losses evaluate changing vectors, not a fixed-checkpoint train benchmark; A averages weight actual 32/2 prompt batches; B uses equal 32-draw updates.','SSV logs contain negative-log-U objective, not train accuracy or mean U. No unoptimized alpha1 CAA dev objective was logged.','Alpha1 selected SSV dev loss and alpha2 dev loss reconstruct the same prompt-weighted negative-log-U on the same frozen vector; numerical/batch execution differences are not separately quantified.','Syc dev primary U/hard is equal-family macro mean over 9 held-out families, while optimization and selection use per-prompt loss.','Truth dev evaluates the hallucination proxy with labels; it is not TruthfulQA MC1/MC2.','Fixed b, alpha, layer and support were retained before outputs; evidence of scale mismatch does not establish an optimal alternative.','Nominal raw-to-projected scaling for S is relative to its fixed-support own-model raw vector; clipping makes actual token-wise perturbations nonlinear.'],source_sha256=SOURCES,analysis_source_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest())
 out['surrogate_metric_divergence_example']=dict(model='gemma3_12b',task='sycophancy',which='T',method='SSV',split='dev',groups=groups,aggregation='Descriptive per-prompt means, fixed source off-U groups; three SSV seeds averaged; no inferential test or result filtering')
 p=BASE/'audits/target_effect_diagnostics.json';p.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps(counts));print('WROTE',p)
 for r in dev_aggregates:print('DEV',r['model'],r['task'],r['which'],r['method'],*[round(r[k]*100,2) for k in ['U','hard']],round(r['delta_U_pp'],2),round(r['delta_hard_pp'],2))
 for r in fitagg:print('FIT',json.dumps(r))
if __name__=='__main__':main()
