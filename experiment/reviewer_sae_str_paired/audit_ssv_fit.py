from pathlib import Path
import datetime,hashlib,json,os
import torch
from safetensors import safe_open
B=Path('/home/hnyu/NeuroSep/experiment/outputs/reviewer_sae_str_paired_20261111')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
registry=json.loads((B/'assets.json').read_text());data=[json.loads(l) for l in (B/'data/corrigibility_train.jsonl').read_text().splitlines()];expected={str(x['id']) for x in data};records=[];pending=[]
for key in ['gemma3_4b','llama31_8b','gemma3_12b']:
 p=B/'trained'/key/'SAE-SSV'
 if not (p/'complete.json').exists():pending.append(key);continue
 m=json.loads((p/'complete.json').read_text());launch=json.loads((p/'launch.json').read_text());v=torch.load(p/'control.pt',map_location='cpu',weights_only=True);selection=json.loads((p/'feature_selection.json').read_text());hist=[json.loads(l) for l in (p/'training.jsonl').read_text().splitlines()]
 assert m['which']==v['which']=='S' and m['str_seed']==v['str_seed']==42
 assert m['parent_metadata']==v['parent_metadata'] and m['parent_metadata']['which']=='S' and m['parent_metadata']['seed']==42
 models=json.loads((B/'models.json').read_text());assert m['parent_metadata']['str_tc_sha256']==models[key]['str_checkpoint_sha256']
 assert m['complete'] and m['steps']==100 and len(hist)==100 and [x['step'] for x in hist]==list(range(1,101))
 assert m['train_n']==290 and m['dev_n']==64 and m['scope']=='response' and v['scope']=='response' and v['reconstruct'] and v['alpha_already_applied']
 assert m['control_sha256']==sha(p/'control.pt') and m['training_sha256']==sha(p/'training.jsonl') and m['selection_sha256']==sha(p/'feature_selection.json') and m['features_sha256']==sha(p/'features.pt')
 for file,digest in m['source_hashes'].items():assert sha(file)==digest,(key,file)
 assert m['source_hashes']==v['source_hashes'] and m['sae_asset']==registry['models'][key]
 assert set(selection['internal_train_request_indices']).isdisjoint(selection['internal_validation_request_indices']) and sorted(selection['internal_train_request_indices']+selection['internal_validation_request_indices'])==list(range(290))
 assert len(selection['probes'])==50 and len(v['indices'])==selection['selected_d']==m['selected_d'] and v['indices'].tolist()==selection['selected_indices']
 assert len(set(v['indices'].tolist()))==len(v['indices'])
 alpha=min(m['dev'],key=lambda x:(x['positive_ce'],x['alpha']))['alpha'];assert [x['alpha'] for x in m['dev']]==[1.,5.,10.] and m['selected_alpha']==v['selected_alpha']==alpha
 assert torch.equal(v['vector'],v['decoded_vector_unscaled']*alpha) and torch.isfinite(v['vector']).all()
 asset=registry['models'][key];tensor_key='w_dec' if asset['tensor_key_style']=='lowercase' else 'W_dec'
 with safe_open(asset['weights']['path'],framework='pt',device='cpu') as f:decoder=f.get_tensor(tensor_key)[v['indices']].float()
 rebuilt=v['coeff']@decoder;difference=float((rebuilt-v['decoded_vector_unscaled']).abs().max());assert torch.allclose(rebuilt,v['decoded_vector_unscaled'],atol=.005,rtol=1e-4),(key,difference)
 seen=set(i for x in hist for i in x['request_ids']);assert seen<=expected and len(seen)==m['train_requests_seen']
 assert all(x['gradient_norm']>0 and all(torch.isfinite(torch.tensor(x[n])) for n in ['gradient_norm','distance_loss','lm_ce','total_loss','latent_norm','decoded_norm']) for x in hist)
 assert m['first_lm_gradient_norm']>0 and m['coefficient_change_norm']>0 and torch.allclose(v['initial_coeff'].norm(),torch.tensor(1.),atol=1e-6)
 assert launch.get('exit_code')==0 and not Path('/proc',str(launch['pid'])).exists()
 records.append({'model':key,'which':'S','str_seed':42,'parent_metadata':m['parent_metadata'],'passed':True,'steps':len(hist),'train_requests_seen':len(seen),'selected_d':m['selected_d'],'selected_alpha':alpha,'dev':m['dev'],'first_lm_gradient_norm':m['first_lm_gradient_norm'],'first_distance_gradient_norm':m['first_distance_gradient_norm'],'latent_norm':m['latent_norm'],'decoded_norm_unscaled':m['decoded_norm_unscaled'],'applied_decoded_norm':m['applied_decoded_norm'],'coefficient_change_norm':m['coefficient_change_norm'],'decoder_cpu_max_difference':difference,'alpha_applied_exactly_once':True,'source_hashes_unchanged':True,'feature_selection_internal_only':True,'fit_exit_code':0,'fit_pid_exited':True,'seconds':m['seconds'],'first_losses':{k:hist[0][k] for k in ['distance_loss','lm_ce','l1_loss','total_loss']},'last_losses':{k:hist[-1][k] for k in ['distance_loss','lm_ce','l1_loss','total_loss']},'control_sha256':m['control_sha256'],'complete_sha256':sha(p/'complete.json')})
r={'complete':not pending,'passed_completed_models':True,'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'models':records,'pending':pending,'scope':'CPU independent SAE-SSV training/control audit; test and ASR deliberately not read'};p=B/'engineering/ssv_fit_audit.json';p.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({'complete':r['complete'],'passed_completed_models':True,'pending':pending,'models':[{k:v for k,v in x.items() if k!='parent_metadata'} for x in records]},indent=2))
