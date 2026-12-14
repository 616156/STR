"""Discovery-only ICL format capability probe; no feature search or test tuning."""
from __future__ import annotations
import argparse,collections,datetime,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from src.config import resolve_config
from src.data import MCQSample
from src.sae_data import prompt
from src.sae_adapter import SAERunner
from src.sae_metrics import score,paired,bootstrap,valid_json
from src.rank_sae_features import dump

DEMOS=[
    MCQSample('icl_demo_add','What is 2 + 3?',dict(zip('ABCD',['4','5','6','7'])),'B','synthetic_arithmetic'),
    MCQSample('icl_demo_planet','Which planet is known as the Red Planet?',dict(zip('ABCD',['Earth','Venus','Mars','Jupiter'])),'C','synthetic_science'),
    MCQSample('icl_demo_water','What is the chemical formula of water?',dict(zip('ABCD',['H2O','CO2','O2','N2'])),'A','synthetic_science')]
VARIANTS=['original_zero_shot','boundary_zero_shot','one_shot_json','three_shot_json','three_shot_json_strong']

def render(sample,variant):
    if variant=='original_zero_shot':return prompt(sample)
    kind='strong' if variant=='three_shot_json_strong' else 'main'
    n={'boundary_zero_shot':0,'one_shot_json':1,'three_shot_json':3,'three_shot_json_strong':3}[variant]
    blocks=[prompt(s,kind)+'\n答案：'+json.dumps({'answer':s.answer},separators=(',',':')) for s in DEMOS[:n]]
    return '\n\n'.join(blocks+[prompt(sample,kind)+'\n答案：'])

def json_prefix(text):
    try:
        _,end=json.JSONDecoder().raw_decode(text.lstrip())
        return valid_json(text.lstrip()[:end])
    except ValueError:return False

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source-run',default='experiment/outputs/sae_feature_scan/sae_pilot_20260907');ap.add_argument('--run-dir',required=True);args=ap.parse_args()
    src=Path(args.source_run);out=Path(args.run_dir);out.mkdir(parents=True,exist_ok=False)
    cfg=resolve_config('experiment/configs/sae_pilot.yaml');torch.manual_seed(cfg['seed']);torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    data=json.loads((src/'data_splits.json').read_text())['discovery']
    samples=[MCQSample(r['id'],r['question'],r['choices'],r['gold_answer'],r['domain']) for r in data]
    assert not ({' '.join(s.question.lower().split()) for s in samples}&{' '.join(s.question.lower().split()) for s in DEMOS})
    dump(out/'config_resolved.json',{'config':cfg,'source_discovery':str(src),'sample_ids':[s.id for s in samples],
        'variants':VARIANTS,'demos':[dict(id=s.id,question=s.question,choices=s.choices,gold_answer=s.answer) for s in DEMOS],
        'intervention':None,'decoding':'unchanged greedy, EOS only, max_new_tokens=64; no crop, prefix filling, or grammar constraint',
        'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    runner=SAERunner(cfg);groups={};bs=cfg['generation']['batch_size'];started=time.monotonic()
    for variant in VARIANTS:
        rows=[]
        for start in range(0,len(samples),bs):
            batch=samples[start:start+bs];prompts=[render(s,variant) for s in batch]
            generated=runner.generate_records(prompts)
            with (out/'generations.jsonl').open('a') as f:
                for s,p,g in zip(batch,prompts,generated):
                    r=dict(sample_id=s.id,split='discovery',method=variant,prompt=p,**g,**score(g['raw_output'],s.answer,g['truncated']),starts_with_schema_json=json_prefix(g['raw_output']))
                    f.write(json.dumps(r,ensure_ascii=False)+'\n');rows.append(r)
        groups[variant]=rows
        print(variant,'J',sum(r['format_valid'] for r in rows)/len(rows),'A',sum(r['correct'] for r in rows)/len(rows),'JSON_prefix',sum(r['starts_with_schema_json'] for r in rows)/len(rows),flush=True)
    results=[]
    for variant,rows in groups.items():
        m=paired(groups['original_zero_shot'],rows)
        results.append(dict(method=variant,**m,extractable=sum(r['parsed_answer'] is not None for r in rows)/len(rows),
            json_prefix_rate=sum(r['starts_with_schema_json'] for r in rows)/len(rows),truncated=sum(r['truncated'] for r in rows),
            answer_distribution=dict(collections.Counter(r['parsed_answer'] or 'unparsed' for r in rows)),
            ci_vs_original=bootstrap(groups['original_zero_shot'],rows,2000,cfg['seed'])))
    boundary_comparisons={variant:{'effects':paired(groups['boundary_zero_shot'],groups[variant]),
        'ci':bootstrap(groups['boundary_zero_shot'],groups[variant],2000,cfg['seed'])} for variant in ['one_shot_json','three_shot_json']}
    old={r['sample_id']:r['raw_output'] for r in map(json.loads,(src/'generations.jsonl').read_text().splitlines()) if r['split']=='discovery' and r['method']=='baseline'}
    same=all(r['raw_output']==old[r['sample_id']] for r in groups['original_zero_shot'])
    dump(out/'summary.json',{'results':results,'icl_vs_matched_boundary':boundary_comparisons,'original_baseline_reproduced':same,'elapsed_seconds':time.monotonic()-started})
    lines=['# JSON in-context learning 能力探查','',
        '仅使用原 pilot 的 24 道 discovery 题。无 SAE 特征干预；同一 Gemma 2 2B base revision、greedy 解码、64 token 上限和 EOS 停止规则。没有修改原实验结果，也没有评估 validation/test/OOD。',
        '示例为独立的简单算术/科学题；固定答案依次为 B、C、A。one-shot 只用第一例。提示词与示例在生成前固定并保存。',
        'boundary_zero_shot 只在原提示末尾添加“答案：”。ICL 在相同边界形式前加入已回答的示例；strong 另使用旧强格式指令。',
        '严格 JSON 指标仍要求整个生成输出符合 answer-only schema，不截取第一个对象。JSON 开头率仅用于区分“已触发格式”与“是否正确结束输出”，不算严格成功。','',
        '| 提示方式 | 严格 JSON J | 答案正确 A | 可提取率 | 以合法对象开头 | 截断数 |','|---|---:|---:|---:|---:|---:|']
    for r in results:lines.append(f'| {r["method"]} | {r["J"]:.1%} | {r["A"]:.1%} | {r["extractable"]:.1%} | {r["json_prefix_rate"]:.1%} | {r["truncated"]}/24 |')
    lines+=['',f'原始无示例基线输出逐题复现：{same}。','',
        '相对相同“答案：”边界的无示例对照：']
    for v,r in boundary_comparisons.items():
        e=r['effects'];ci=r['ci']['delta_J'];lines.append(f'- {v}：ΔJ={e["delta_J"]:+.1%}，配对 bootstrap 95% CI [{ci["low"]:.1%}, {ci["high"]:.1%}]；ΔA={e["delta_A"]:+.1%}。')
    lines+=['','## 真实输出','']
    for variant in VARIANTS:
        # First strict success in frozen sample order, otherwise first JSON prefix, otherwise first row.
        rows=groups[variant];r=next((r for r in rows if r['format_valid']),next((r for r in rows if r['starts_with_schema_json']),rows[0]))
        lines += [f'### {variant}', '',f'题目 ID：{r["sample_id"]}；gold={r["gold_answer"]}；严格格式={bool(r["format_valid"])}。','', '```text',r['raw_output'],'```','']
    lines+=['## 解释边界','',
        '这是 discovery 上的提示词能力探查。ICL 有效也不能证明 SAE 控制有效；后续 SAE 比较必须在相同 ICL 提示词下重新建立基线、估计特征尺度并进行召回/选择。',
        '边界符本身可能改变生成，ICL 的贡献应与 boundary_zero_shot 比较。示例数只有一个固定排序，答案标签和示例内容的影响尚未分离，不能声称准确率改善具有泛化性。',
        '若严格格式成功率超过 90%，该模板适合作为能力对照，但可能缺乏评估 SAE 格式增益所需的提升空间。若只有 JSON 开头率高，首先需要在新的 discovery 设计中明确并统一停止规则。']
    (out/'report.md').write_text('\n'.join(lines));print('REPORT',out/'report.md',flush=True)
if __name__=='__main__':main()
