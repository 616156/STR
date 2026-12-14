"""Validate answer_boundary_v1 on discovery, without selecting SAE features."""
import argparse,json,sys,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from src.config import resolve_config
from src.sae_adapter import SAERunner
from src.sae_data import prompt
from src.data import MCQSample
from src.sae_metrics import score,paired,bootstrap
from src.rank_sae_features import dump

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='experiment/configs/sae_boundary_pilot.yaml');p.add_argument('--run-dir',required=True);a=p.parse_args()
    cfg=resolve_config(a.config);out=Path(a.run_dir);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(8);torch.manual_seed(cfg['seed']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    raw=json.loads(Path(cfg['data']['reuse_discovery_from']).read_text())['discovery']
    samples=[MCQSample(r['id'],r['question'],r['choices'],r['gold_answer'],r['domain']) for r in raw]
    dump(out/'config_resolved.json',cfg)
    variants=[('zero_shot','main',0),('one_shot','main',1),('three_shot','main',3),('strong_prompt','strong',3),('plain','plain',1)]
    dump(out/'preregistered_plan.json',{'variants':variants,'gates':cfg['protocol_gate'],'main':'one_shot','scope':'discovery_only','n':len(samples)})
    r=SAERunner(cfg);groups={};start=time.monotonic()
    for name,kind,shots in variants:
        rows=[];bs=cfg['generation']['batch_size']
        for begin in range(0,len(samples),bs):
            batch=samples[begin:begin+bs];prompts=[prompt(s,kind,cfg,shots) for s in batch]
            gs=r.generate_records(prompts)
            with (out/'generations.jsonl').open('a') as f:
                for sample,p,g in zip(batch,prompts,gs):
                    row=dict(sample_id=sample.id,method=name,split='discovery',prompt=p,**g,**score(g['answer_text'],sample.answer,g['truncated']))
                    f.write(json.dumps(row,ensure_ascii=False)+'\n');rows.append(row)
        groups[name]=rows
        print(name,'J',sum(x['format_valid'] for x in rows)/len(rows),'A',sum(x['correct'] for x in rows)/len(rows),'completion',sum(x['completed_normally'] for x in rows)/len(rows),flush=True)
    # Real model tests use exact same prompts: batch vs individual and alpha=0.
    ps=[prompt(s,cfg=cfg) for s in samples[:4]];batch=r.generate_records(ps);single=[r.generate_records([p])[0] for p in ps]
    ic={'feature':0,'alpha':0.,'scale':1.,'position':'prompt_and_generation','mode':'add'}
    zero=r.generate_records(ps,ic)
    for x,y,z in zip(batch,single,zero):
        for key in ['raw_generated_token_ids','answer_text','stop_reason']:
            assert x[key]==y[key],('batch_single',key);assert x[key]==z[key],('zero',key)
    nonzero=r.generate_records(ps,dict(ic,alpha=1.))
    for row in nonzero:
        assert row['effective_intervention_count']==row['generated_token_count']
        assert all(e['active_rows'][e['batch_row']] for e in row['intervention_events'])
    only=r.generate_records(ps,dict(ic,alpha=1.,position='prompt_only'))
    assert all(x['effective_intervention_count']==1 for x in only)
    dump(out/'generation_checks.json',{'passed':True,'batch_vs_single_exact':True,'zero_intervention_exact':True,
        'active_intervention_count_matches_generation':True,'prompt_only_count_one':True,'completion_lengths':[x['generated_token_count'] for x in nonzero]})
    summary=[]
    for name,rows in groups.items():
        m=paired(groups['one_shot'],rows)
        m.update(method=name,completion_rate=sum(x['completed_normally'] for x in rows)/len(rows),
            marker_rate=sum(x['stop_reason']=='marker' for x in rows)/len(rows),eos_rate=sum(x['stop_reason']=='eos' for x in rows)/len(rows),
            extractable_rate=sum(x['parsed_answer'] is not None for x in rows)/len(rows),
            J_completed=sum(x['completed_normally'] and x['format_valid'] for x in rows)/len(rows),
            ci=bootstrap(groups['one_shot'],rows,2000,cfg['seed']))
        summary.append(m)
    main=next(x for x in summary if x['method']=='one_shot');gate=cfg['protocol_gate']
    passed=main['completion_rate']>=gate['min_completion_rate'] and main['extractable_rate']>=gate['min_extractable_rate'] and main['J']<=gate['max_baseline_json']
    dump(out/'summary.json',{'results':summary,'main_gate_passed':passed,'elapsed_seconds':time.monotonic()-start})
    lines=['# 固定停止协议 discovery 验证','',f'主方案为预设 1-shot；通过可评价性门槛：{passed}。24 道复用 discovery 题；未查看新 validation/test/OOD。',
        '主协议：生成首个完整换行 + <END_ANSWER>、原生 EOS 或 64-token 上限；仅剥离传输边界，正文不做 JSON 裁剪。','',
        '| 模板 | J | A | 正常结束 | marker | EOS | 答案可提取 | J_completed |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in summary:lines.append(f'| {x["method"]} | {x["J"]:.1%} | {x["A"]:.1%} | {x["completion_rate"]:.1%} | {x["marker_rate"]:.1%} | {x["eos_rate"]:.1%} | {x["extractable_rate"]:.1%} | {x["J_completed"]:.1%} |')
    lines+=['','逐样本/批量有效 token 完全相同、零干预完全相同、非零干预仅作用于活跃行、prompt-only 位置检查通过。','',
        '正文正确率、答案变化与配对 bootstrap 95% 区间见 summary.json；逐题 prompt、原始 token、原始输出、评分正文与停止原因见 generations.jsonl。',
        '这是提示词/停止协议能力诊断，其相对旧 EOS-only 设置的改善不能计作 SAE 干预效果。']
    (out/'report.md').write_text('\n'.join(lines));print('GATE',passed,flush=True)
if __name__=='__main__':main()
