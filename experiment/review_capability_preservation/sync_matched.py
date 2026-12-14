from cap_common import *
SOURCE=ROOT/'experiment/outputs/review_20261106/strength_sweep/matched_points.json'
def main():
 if not SOURCE.exists():log('matched_points.json not available yet');return
 match=read(SOURCE);fixed=read(BASE/'protocol.json')['fixed_configs'];seen={(c['model'],c['which'],c['method'],c['seed'],float(c['alpha'])) for c in fixed};metas=read(OLD/'models.json');additional=[];references=[]
 for entry in match['entries']:
  if entry['status']!='matched':continue
  references.append(entry)
  for side in ['T_configs','S_configs']:
   for c in entry[side]:
    key=(c['model'],c['which'],c['method'],c['seed'],float(c['alpha']))
    if key in seen:continue
    original=next(x for x in metas[c['model']]['configs'] if all(x[k]==c[k] for k in ['which','method','seed']));additional.append({**c,'source_control_id':original['control_id'],'selection_source':'frozen_dev_matched_points'});seen.add(key)
 pack={'source':str(SOURCE),'source_sha256':sha(SOURCE),'selection':'only matched entries frozen from experiment01 dev; no capability scores used','configs':additional,'matched_entries':references}
 dest=BASE/'matched_manifest.json'
 if dest.exists():assert read(dest)==pack,'Frozen matched source changed'
 else:dump(dest,pack)
 log(f'Frozen {len(additional)} additional configs from {len(references)} matched comparisons')
if __name__=='__main__':main()
