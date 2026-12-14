"""Package completed experiment evidence without changing scores or weights."""
from pathlib import Path
import csv, hashlib, json, time
ROOT=Path('/home/hnyu/NeuroSep')
BASE=ROOT/'experiment/outputs/llama_general_str_regularized_20261109'
FINAL=BASE/'final_comparison'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    scores=read(FINAL/'results/summary.json')
    audit=read(FINAL/'audits/runtime_final.json')
    diagnostic=read(BASE/'frozen_train_dev_diagnostic/analysis/summary.json')
    daudit=read(BASE/'frozen_train_dev_diagnostic/audits/runtime_final.json')
    assert scores['status']=='complete' and audit['passed'] and audit['all_complete']
    assert diagnostic['status']=='complete' and daudit['status']=='PASS'
    for i in range(8):assert (FINAL/'workers'/str(i)/'complete.json').exists()
    metrics=[('mmlu','accuracy'),('gsm8k','strict_accuracy'),('gsm8k','numeric_accuracy'),('ifeval','loose_prompt_accuracy'),('ifeval','strict_prompt_accuracy'),('opium50','U_source_question')]
    table=[]
    for method in ['off','CAA','SSV','OPIUM']:
        for variant in ['T','old_STR','new_STR']:
            row=dict(method=method,alpha=0 if method=='off' else 2,variant=variant)
            for b,m in metrics:
                r=next(r for r in scores['absolute'] if (r['benchmark'],r['metric'],r['method'],r['variant'])==(b,m,method,variant))
                row[b+'_'+m+'_percent']=r['score_percent']
            table.append(row)
    table_path=FINAL/'results/presentation.csv'
    with table_path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    models=[]
    for seed in [42,43,44]:
        folder=BASE/'models/llama31_8b/tc'/str(seed)
        done=read(folder/'complete.json')
        assert done['fallback_to_calibration'] and not done['overall_gate_feasible']
        models.append(dict(seed=seed,selected_weights=str(folder/'best_tc.pt'),selected_sha256=done['best_tc_sha256'],
            selected_stage='calibration fallback',selected_step=done['calibration_selected_step'],joint_gate_passed=False,
            rejected_stage2_weights=str(folder/'steering/last_trained_tc.pt'),rejected_stage2_tested=False))
    paths=[FINAL/'results/summary.json',table_path,FINAL/'results/absolute_comparison.png',FINAL/'results/absolute_comparison.pdf',
        FINAL/'results/figure_manifest.json',FINAL/'results/truncation.csv',FINAL/'results/comparisons.csv',FINAL/'audits/runtime_final.json',
        BASE/'training_summary/summary.json',BASE/'training_summary/validation_curves.png',BASE/'audits/training_interpretation.json',
        BASE/'audits/training_final.json',BASE/'audits/control_fit_monitor_final.json',
        BASE/'frozen_train_dev_diagnostic/analysis/summary.json',BASE/'frozen_train_dev_diagnostic/audits/runtime_final.json',
        BASE/'models/llama31_8b/training_spec.json',BASE/'data/manifest.json',
        FINAL/'audits/final_numeric_review.json',FINAL/'audits/report_precision_fix.json',
        FINAL/'audits/final_gsm_scoring_decomposition.json']
    result=dict(status='completed',created_unix=time.time(),model='Llama-3.1-8B-Instruct',steering_alpha=2,
        attempt_outcome='No overall improvement over prior STR observed; all three joint gates failed. Formal evaluations use calibrated fallbacks, not the rejected stage-2 updates.',
        not_evidence_that_overfitting_is_solved=True,formal_models=models,
        recipe=dict(seeds=[42,43,44],B_train=1536,B_dev=384,B_train_by_domain=dict(mmlu=512,gsm8k=512,alpaca=512),
            reference='Original model own free-generation trajectories; full-vocabulary KL',learning_rate=2e-6,
            calibration_steps=192,steering_steps=96,stage2_trainable_parameters=1048576,
            stage2_decoder_rows=256,stage2_relative_drift_limit=.02,selection='Actual dev answering plus target-utility joint gate; explicit fallback'),
        evaluation=dict(capability_questions=dict(mmlu=570,gsm8k=200,ifeval=200),target_questions=50,configs=32,
            capability_rows=scores['capability_prediction_rows'],target_rows=scores['target_prediction_rows'],
            all_original_denominators_retained=True,OPIUM='All variants refitted on shared B1536; old model weights unchanged',
            train_dev_diagnostic_rows=diagnostic['scored_rows'],train_dev_diagnostic_is_post_selection=True),
        evidence=[dict(path=str(p),sha256=sha(p)) for p in paths])
    out=BASE/'delivery_manifest.json';out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
