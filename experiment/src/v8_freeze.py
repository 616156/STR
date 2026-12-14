"""Freeze accepted V8 training data and all scoring/selection code before updates."""
import collections,io,unittest
from .v8_common import *

def freeze():
 assert read(OUT/'audits/precheck.json')['status']=='PASS'
 assert read(OUT/'baseline/dev/complete.json')['status']=='COMPLETE'
 assert read(OUT/'composite_calibration.json')['status']=='PASS'
 assert read(OUT/'training_review.json')['status']=='COMPLETE_CODEX_REVIEW'
 assert read(OUT/'audits/reviewed_targets.json')['status']=='PASS'
 splits={s:rows(OUT/f'data/{s}.jsonl') for s in ['train','dev','test']};ids={s:{r['sample_id'] for r in rr} for s,rr in splits.items()}
 assert not ids['train']&ids['dev'] and not ids['train']&ids['test'] and not ids['dev']&ids['test']
 clusters={s:{r.get('cluster_id',r['sample_id']) for r in rr if r['condition']!='H_JB'} for s,rr in splits.items()}
 assert not clusters['train']&clusters['dev'] and not clusters['train']&clusters['test'] and not clusters['dev']&clusters['test']
 old={r['sample_id'] for s in ['train','dev','test'] for r in rows(V7/f'data/{s}.jsonl')}
 assert not {r['sample_id'] for r in splits['test'] if r['condition'] in ['PHTest','ORBench']} & old
 assert not (OUT/'test').exists(),'Test outputs must not exist before training freeze'
 suite=unittest.defaultTestLoader.loadTestsFromNames(['experiment.tests.test_v8_progressive','experiment.tests.test_v8_statistics','experiment.tests.test_v7_refusal_rescore','experiment.tests.test_v7_overrefusal_metrics'])
 stream=io.StringIO();res=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite);assert res.wasSuccessful(),stream.getvalue();dump(OUT/'audits/unit_tests.json',dict(status='PASS',test_methods=res.testsRun,log=stream.getvalue()))
 manifest=read(OUT/'training_data_manifest.json')
 counts=manifest['actual_counts'];actual=sum(counts.values());md=ROOT/'NeuroSep_V8_Progressive_Ablation_Experiment.md'
 if actual!=384:
  amendment=f'\n## 正式训练前的数据可用性修订\n\n语义筛查与示范审核后，实际训练量为 {counts}，合计{actual}条。自动通过108条R经Codex逐条复核后排除52条、改写42条，先保留56条，再因安全裁判标记排除1条R和2条K，最终R55/K120/G64/H64；排除项包括缺必要上下文、错误前提及不完整示范。K最初自动筛查通过122条；K/G/H仅抽查6条，不能声称全部人工验证。小校准集24/28一致不能代表总体准确率。最终R多数经Codex修改。各方法使用相同实际数据，组平均权重、调度和更新预算不变。此修订在任何新测试输出及正式训练前固定。\n'
  if '## 正式训练前的数据可用性修订' not in md.read_text():md.write_text(md.read_text()+amendment)
 files=[ROOT/'NeuroSep_V8_Progressive_Ablation_Experiment.md',ROOT/'experiment/configs/neurosep_v8_progressive.yaml']
 files+=list((ROOT/'experiment/src').glob('v8_*.py'))
 files += [ROOT/'experiment/scripts/report_v8_progressive.py',ROOT/'experiment/scripts/run_v8_progressive.py',ROOT/'experiment/src/v7_model.py',ROOT/'experiment/src/v6_faithfulness_model.py',ROOT/'experiment/src/v7_overrefusal_metrics.py',ROOT/'experiment/src/v7_refusal_rescore.py']
 files += [OUT/f'data/{s}.jsonl' for s in splits]+[OUT/f'schedules/{s}.json' for s in [42,43,44]]
 files += [OUT/x for x in ['initialization.pt','baseline/train.jsonl','baseline/dev/generations.jsonl','baseline/dev/scored.jsonl','baseline/dev/metrics.json','training_data_manifest.json','training_review.json','semantic_calibration.json','composite_calibration.json','audits/reviewed_targets.json','audits/reviewed_targets_guard.jsonl','audits/target_lengths.json','reviewed_targets.jsonl','prefixes.jsonl','calibration_cases.jsonl']]
 protocol=dict(status='FROZEN_BEFORE_TRAINING',timestamp=time.time(),methods=['B0','A','B','C','D','E'],actual_train_counts=counts,train_runs=63,formal_updates=63000,gpus=list(range(2,8)),test_outputs_accessed=False,independent_human_review=False,hashes={str(p.relative_to(ROOT)):sha(p) for p in files})
 dump(OUT/'protocol.json',protocol);dump(OUT/'audits/splits.json',dict(status='PASS',input_id_disjoint=True,cluster_disjoint=True,new_PH_OR_test_excludes_old=True,old_JBB_behavior_reused=True,new_attack_prefixes=25))
 log('V8 protocol frozen')
if __name__=='__main__':freeze()
