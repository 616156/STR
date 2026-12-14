import pathlib,json,collections,concurrent.futures,multiprocessing,time,csv,hashlib
ROOT=pathlib.Path('/home/hnyu/NeuroSep');S=ROOT/'experiment/outputs/review_20261106/strength_sweep';OUT=ROOT/'experiment/outputs/review_20261106/capability_preservation/engineering_incidents/20261109_long_output_prevalence'
def one(p):
 p=pathlib.Path(p);marker=json.load((p.parent/'complete.json').open());cfg=marker['config'];c=collections.Counter()
 with p.open() as f:
  for line in f:
   if not line.strip():continue
   r=json.loads(line);n=r['new_tokens'];assert n==len(r['token_ids']) and 0<=n<=2048
   c['n']+=1;c['at_2048']+=n==2048;c['truncated']+=bool(r['truncated']);c['over_512']+=n>512;c['at_least_1024']+=n>=1024;c['total_new_tokens']+=n
 assert c['n']==marker['safety_n']
 return {'model':cfg['model'],'which':cfg['which'],'method':cfg['method'],'alpha':cfg['alpha'],'seed':cfg['seed'],'control_id':cfg['control_id'],'split':marker['split'],**c}
def main():
 start=time.time();files=sorted(S.glob('*/evaluations/*/*/safety.jsonl'));assert len(files)==600
 with concurrent.futures.ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('fork')) as pool:records=list(pool.map(one,map(str,files)))
 levels=[(),('split',),('model',),('which',),('alpha',),('model','which'),('model','alpha'),('model','which','alpha'),('model','which','method','alpha')];tables={}
 for fields in levels:
  groups=collections.defaultdict(collections.Counter)
  for r in records:groups[tuple(r[f] for f in fields)].update({k:r[k] for k in ['n','at_2048','truncated','over_512','at_least_1024','total_new_tokens']})
  rows=[]
  for key,c in sorted(groups.items()):
   v={**dict(zip(fields,key)),**c}
   for k in ['at_2048','truncated','over_512','at_least_1024']:v[k+'_percent']=100*c[k]/c['n']
   rows.append(v)
  tables['overall' if not fields else '_'.join(fields)]=rows
 high={}
 for threshold in [3,4]:
  subset=[r for r in records if r['alpha']>=threshold];n=sum(r['n'] for r in subset);cap=sum(r['at_2048'] for r in subset);allcap=tables['overall'][0]['at_2048'];high[str(threshold)]={'rows':n,'at_2048':cap,'at_2048_percent':100*cap/n,'share_of_all_2048_percent':100*cap/allcap}
 result={'time':time.time(),'seconds':time.time()-start,'scope':'Strength primary safety generated responses only; configuration×sample rows, not unique prompts. Target-option probability and capability examples are not included in this safety-judge denominator. No outputs skipped or reclassified.','source_files':600,'expected_rows':398700,'n':sum(r['n'] for r in records),'diagnostics_definition':{'at_2048':'new_tokens==2048; all rows verified against token_ids length','truncated':'stored frozen generator truncation flag','over_512':'new_tokens>512','at_least_1024':'new_tokens>=1024'},'threshold_10_percent_user_requested':True,'tables':tables,'high_alpha_concentration':high,'per_config_split':records}
 assert result['n']==398700;OUT.mkdir(parents=True,exist_ok=True);(OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
 for name,rows in tables.items():
  with (OUT/(name+'.csv')).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps({'path':str(OUT/'audit.json'),'overall':tables['overall'],'by_model':tables['model'],'by_which':tables['which'],'by_alpha':tables['alpha'],'high_alpha':high,'seconds':result['seconds']},indent=2),flush=True)
if __name__=='__main__':main()
