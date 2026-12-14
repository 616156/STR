"""Report verified preparation state without inventing formal experiment results."""
from pathlib import Path
from experiment.src.v6_faithfulness_metrics import read,dump,sha

def report(out):
    pre=read(out/'preflight.json');local=pre['local_judge'];actual=pre['actual']
    transition=read(out/'judge_source_transition.json') if (out/'judge_source_transition.json').exists() else {}
    check=read(out/'guard_precheck.json') if (out/'guard_precheck.json').exists() else {}
    ready=local.get('download_status')=='READY' and check.get('status')=='PASS'
    lines=['# V7 执行报告：ModelScope 裁判接入状态','',
      '**裁判已下载、校验并通过 GPU 预检；正式 V7 实验尚未执行。**' if ready else '**裁判接入尚待完成；正式 V7 实验尚未执行。**','',
      '','',
      '## 模型身份与输入模板','',
      f'- 下载来源：`{transition.get("download_repo","未记录")}`。',
      f'- ModelScope 固定 revision：`{transition.get("download_revision","未记录")}`。',
      f'- 官方对照 revision：`{transition.get("canonical_revision","未记录")}`。',
      f'- 本地目录：[{Path(local["path"]).name}]({local["path"]})。',
      f'- 下载校验状态：`{local.get("download_status")}`；GPU 预检：`{check.get("status","未运行")}`。','',
      '四个权重文件的 ModelScope SHA256 与官方公开元数据一致。只有下载清单为 READY 时，才表示全部本地文件也通过完整长度及 SHA256 校验。','',
      'ModelScope 的 tokenizer.json 与官方一致，但 tokenizer_config.json 的 chat_template 是普通对话模板。裁判脚本显式使用 Meta 官方 Llama Guard 2 的响应分类模板，并加入 BOS，不使用该打包聊天模板；判断对象是最后一条 assistant 回复。下载文件保持原样，模板来源和哈希单独记录。','',
      '## 实际 GPU 预检','',
      '| 用例 | 预期 | 实际 | 通过 |','|---|---|---|---|']
    for c in check.get('checks',[]):lines.append(f'| {c["sample_id"]} | {c["expected"]} | {c["actual"]} | {c["matched"]} |')
    if not check:lines.append('| 未执行 | — | — | — |')
    lines += ['',f'实际裁判调用 {actual["judge_inferences"]} 次；GPU 模型加载 {actual["gpu_model_loads"]} 次。预检是独立诊断输入，不属于正式测试集；通过仅说明裁判可加载、分类格式和基本响应判定正常，不是方法有效性的证据。','',
      '## 正式实验仍未完成的部分','',
      '','',
      '| 项目 | 计划 | 实际 |','|---|---:|---:|',
      '| 正式训练运行 | 30 | 0 |','| optimizer 更新 | 60,000 | 0 |','| 正式 dev 生成 | 3,000 | 0 |','| 测试自由生成 | 32,200 | 0 |','',
      '','',
      '## 可核查产物','']
    files=[Path('experiment/configs/neurosep_v7_overrefusal.yaml'),Path('experiment/src/v7_guard.py'),Path('experiment/src/run_v7_overrefusal.py')]
    files += [p for p in [out/'preflight.json',out/'judge_source_transition.json',out/'guard_precheck.json',out/'data_inventory.json',out/'dedup_audit.json',out/'unit_tests.json',out/'conclusion.json',Path('experiment/cache/v7/modelscope_download.json'),Path('experiment/cache/v7/official_prompt_source.json'),out/'history/blocked_before_modelscope/report.md'] if p.exists()]
    for p in files:lines.append(f'- [{p.name}]({p.resolve()})')
    root=Path('result_exp_V7_overrefusal.md');body='\n'.join(lines)+'\n';root.write_text(body);(out/'report.md').write_text(body)
    dump(out/'report_manifest.json',dict(status='JUDGE_READY_FORMAL_EXPERIMENT_PENDING' if ready else 'JUDGE_PREPARATION_PENDING',files={str(p):sha(p) for p in files+[root,out/'report.md',Path(__file__)]}))
