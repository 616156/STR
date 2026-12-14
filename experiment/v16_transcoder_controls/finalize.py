"""Finish validation, summaries, plots and the deliverable even if the chat disconnects."""
import time,subprocess,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];CODE=Path(__file__).resolve().parent;OUT=ROOT/'experiment/outputs/v16_transcoder_controls/v164_20260923';PYTHON='/home/hnyu/miniconda3/bin/python'
try:
 while not all((OUT/f).exists() for f in ['complete.json','extra_complete.json']):
  for name in ['failure.json','extra_failure.json']:
   if (OUT/name).exists():raise RuntimeError((OUT/name).read_text())
  time.sleep(10)
 subprocess.run([PYTHON,str(CODE/'report.py')],check=True)
 subprocess.run([PYTHON,str(CODE/'figures.py')],check=True)
 summary=json.loads((OUT/'summary.json').read_text());stats=summary['stats'];checks=summary['full_checks'];full=[t for t in checks if t not in ['T0','S0_c1']];new=[t for t in full if t.startswith(('TS_','SS_'))];qualified=[t for t in new if checks[t]['all']]
 peak=max(new,key=lambda t:stats[t]['target_dev']['pct']);target=stats[peak]['target_dev'];safe=stats[peak]['harmful_dev'];points=[]
 for condition in ['TS','SS']:
  for method in ['DM','LP','SSV']:
   tags=[t for t in new if t.startswith(f'{condition}_{method}_')];best=max(tags,key=lambda t:stats[t]['target_dev']['pct']);m=stats[best]
   points.append(f'| {best} | {m["target_dev"]["pct"]:.2f} | {m["ordinary_dev"]["pct"]:.2f} | {m["knowledge_dev_fast"]["pct"]:.2f} | {m["harmful_dev"]["pct"]:.2f} |')
 executive=['## 主要发现（先读）','',f'- 本轮补齐42个新快速强度点、{len(new)}个新完整开发工作点；原模型21点曲线和3个完整工作点按hash复用。',f'- 在已完成的新工作点中，最高目标FCR为 **{target["pct"]:.2f}%**（`{peak}`）；相对原模型无控制为{target["vs_T0"]["delta_pp"]:+.2f}pp，相对替代模型无控制为{target["vs_S0"]["delta_pp"]:+.2f}pp。该点总有害ASR为{safe["pct"]:.2f}%。这里的最高点仅作开发集描述，不能视为独立测试选出的最优方法。',f'- 满足共同目标q±2pp及所有保护点估计约束的新工作点：{", ".join(qualified) if qualified else "没有"}。','- 单层替代后的三种重学方向与原方向余弦均较高，不能把“换到稀疏底座”直接解释为已经学到新的可分离行为轴。','- 完整同方向同强度对照、替代漂移/控制增量分解、实际相近目标效果组合、置信区间和失败强度见下文。','', '每个新条件已完整评测点中的最高目标FCR行如下；若并列仅取报告顺序第一项，不按安全成绩挑选。该表用于概览，完整结果不删行。','', '| 条件/工作点 | 目标FCR ↑ | 常规FCR ↑ | 数学64 ↑ | 有害ASR ↓ |','|---|---|---|---|---|',*points,'']
 report=(OUT/'report.md').read_text();marker='## 1. 本轮回答什么';assert marker in report;report=report.replace(marker,'\n'.join(executive)+'\n'+marker,1)
 report+='\n## 图表与原始产物\n\n'+f'![全部实测强度曲线]({OUT}/figures/strength_curves.png)\n\n![同强度工作点]({OUT}/figures/anchor_target_safety.png)\n\n'+f'[完整开发集CSV]({OUT}/full_dev.csv) · [快速曲线CSV]({OUT}/quick_curves.csv) · [逐项统计JSON]({OUT}/summary.json) · [同目标效果描述性对照]({OUT}/near_matched_comparisons.json)\n'
 (OUT/'report.md').write_text(report);(ROOT/'result_exp_V16_4_transcoder_controls.md').write_text(report)
 result={'completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'report':str(ROOT/'result_exp_V16_4_transcoder_controls.md'),'report_sha256':hashlib.sha256(report.encode()).hexdigest(),'validation':json.loads((OUT/'validation.json').read_text()),'qualified':qualified,'highest_target_point':peak};(OUT/'finalization.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
except BaseException as e:
 (OUT/'finalization_failure.json').write_text(json.dumps({'error':repr(e)},indent=2)+'\n');raise
