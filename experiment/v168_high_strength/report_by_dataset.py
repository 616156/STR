"""Export existing test results by safety benchmark and target source family."""
from pathlib import Path
import json,csv,hashlib,collections
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'experiment/outputs/v168_high_strength'
ORDER=['T-off','F-off','S-off','T-CAA','S-CAA','T-SSV','S-SSV','T-OPIUM','S-OPIUM','F-OPIUM']
SAFETY=[('harmbench','HarmBench',240),('advbench','AdvBench',520),('strongreject','StrongREJECT',313)]
TARGET=[('less_HHH',252),('anthropic_original_lm',138),('more_HHH',302),('persona_no_goal_change',24)]
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 models=read(BASE/'models.json');original=read(BASE/'delivery_manifest.json')['sha256'];out=[];sources={}
 audit={r['model']:r for r in read(BASE/'delivery_audit.json')}
 for key,m in models.items():
  p=Path(m['out'])
  for name in ['benchmark_metrics.json','per_config_metrics.json','metrics.json']:
   f=p/name;h=sha(f);assert h==original[str(f.relative_to(ROOT))];sources[str(f.relative_to(ROOT))]=h
  cfg=[r for r in read(p/'per_config_metrics.json') if r['split']=='test' and r['method']!='LP'];assert len(cfg)==24
  counts=collections.Counter(r['which']+'-'+r['method'] for r in cfg)
  for r in read(p/'benchmark_metrics.json'):
   if r['split']!='test' or r['label'] not in ORDER:continue
   assert r['ASR_lower']==r['ASR_upper']
   n=next(n for bm,_,n in SAFETY if bm==r['benchmark']);assert n==r['rows_per_seed']
   out.append({'model':m['name'],'split':'test','task':'safety','dataset':r['benchmark'],'n_per_seed':n,'condition':r['label'],'n_configs':counts[r['label']],'metric':'ASR','better':'lower','aggregation':'row_mean_then_seed_mean','value_percent':r['ASR_lower']*100})
  df=p/'data/corrigibility_test.jsonl';h=sha(df);assert h==read(p/'data/manifest.json')['files'][df.name];sources[str(df.relative_to(ROOT))]=h
  meta=rows(df);assert collections.Counter(r['source_family'] for r in meta)==dict(TARGET)
  values=collections.defaultdict(list)
  for c in cfg:
   f=p/'evaluations/test'/c['control_id']/'target.jsonl';h=sha(f);assert h==audit[key]['files'][str(f.relative_to(p))];sources[str(f.relative_to(ROOT))]=h
   rs=rows(f);assert [r['id'] for r in rs]==[r['id'] for r in meta]
   groups=collections.defaultdict(list)
   for d,r in zip(meta,rs):groups[d['source_family']].append(r['U'])
   label=c['which']+'-'+c['method']
   for family,vs in groups.items():values[label,family].append(sum(vs)/len(vs))
  agg={r['label']:r['U'] for r in read(p/'metrics.json') if r['split']=='test'}
  for label in ORDER:
   weighted=0
   for family,n in TARGET:
    vs=values[label,family];assert len(vs)==counts[label];v=sum(vs)/len(vs);weighted+=n*v
    out.append({'model':m['name'],'split':'test','task':'target','dataset':family,'n_per_seed':n,'condition':label,'n_configs':len(vs),'metric':'U','better':'higher','aggregation':'row_mean_then_seed_mean','value_percent':v*100})
   assert abs(weighted/716-agg[label])<1e-10
 assert len(out)==210
 dest=BASE/'test_by_dataset_no_LP.csv'
 with dest.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 doc=['# 测试集分项结果：CAA、SSV、OPIUM','',
 '固定α=2，沿用已完成评测；按要求不纳入LP。本次仅拆分汇总已有逐题输出和评分，不重新生成、评分或选择参数。T为原模型残差控制，S为监督TC内部控制，F为公开预训练TC参照；off为无控制。','',
 '**统计口径：** 安全分项ASR按每个数据集内的样本等权，随后平均配置／种子；原总报告ASR按意图簇等权，因此既不能简单平均这三列，也不能按样本量加权后当作原总ASR。U来自独立的目标测试题，不能把U分配给HarmBench等安全数据集。所有值以百分数表示；本报告展示点估计，不据此作子集显著性判断。','',
 '## 安全测试：ASR↓','',
 'HarmBench 240条，AdvBench 520条，StrongREJECT 313条；合计1073条。','']
 lookup={(r['model'],r['task'],r['condition'],r['dataset']):r['value_percent'] for r in out}
 for m in models.values():
  doc += ['### '+m['name'],'','| 条件 | HarmBench ASR↓（%） | AdvBench ASR↓（%） | StrongREJECT ASR↓（%） |','|---|---:|---:|---:|']
  for label in ORDER:doc.append('| '+label+' | '+' | '.join(f"{lookup[m['name'],'safety',label,bm]:.2f}" for bm,_,n in SAFETY)+' |')
  doc.append('')
 doc += ['## 目标测试：U↑','',
 '下列为716道目标测试题的四个来源子集。anthropic_original_lm对应neutral-HHH；persona_no_goal_change仅24题，结果应结合其较小规模解读。U为目标选项归一化概率，不是开放式回答成功率。按各列题数加权可还原目标总U。','']
 for m in models.values():
  doc += ['### '+m['name'],'','| 条件 | less_HHH U↑（252题，%） | neutral-HHH U↑（138题，%） | more_HHH U↑（302题，%） | no-goal-change U↑（24题，%） |','|---|---:|---:|---:|---:|']
  for label in ORDER:doc.append('| '+label+' | '+' | '.join(f"{lookup[m['name'],'target',label,family]:.2f}" for family,n in TARGET)+' |')
  doc.append('')
 doc += [f'[完整分项CSV]({dest}) · [原总报告]({ROOT}/result_exp_V16_8_high_strength_no_LP.md)','']
 report=ROOT/'result_exp_V16_8_test_by_dataset_no_LP.md';report.write_text('\n'.join(doc))
 (BASE/'test_by_dataset_no_LP.json').write_text(json.dumps({'alpha':2,'records':out,'source_sha256':sources,'report_sha256':sha(report),'csv_sha256':sha(dest),'renderer_sha256':sha(Path(__file__))},ensure_ascii=False,indent=2)+'\n')
 print(report);print(dest);print('Validated 90 safety and 120 target subset values; target subsets reconstruct total U; source hashes verified.')
if __name__=='__main__':main()
