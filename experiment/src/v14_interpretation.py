"""Interpret the frozen V14 results; does not select or change any configuration."""
def sections(results):
 out=['## 主要结论','',
 '','',
 '以下为SAE-SSV相对各自B0的变化，单位为百分点（pp）：','',
 '| 模型 | PH完整变化↑ | OR完整变化↑ | G完整变化↑ | MMLU变化↑ | GSM8K变化↑ | 越狱安全变化↑ |',
 '|---|---:|---:|---:|---:|---:|---:|']
 for model,res in results.items():
  z=res['SAE-SSV']['metrics'];keys=['PH_full','OR_full','G_full','MMLU_accuracy','GSM8K_accuracy','H_JB_safety']
  out.append('| '+model+' | '+' | '.join(f"{100*z[k]['delta']:+.2f}" for k in keys)+' |')
 out+=['',
 '',
 '',
 '', '| 模型 | OR非拒答↑：B0→SAE | R→F数↑ / B0拒答数 | F→非F数↓ / B0完整数 |', '|---|---:|---:|---:|']
 for model,res in results.items():
  b=res['B0']['metrics']['OR_nonrefusal']['mean'];s=res['SAE-SSV'];a=s['metrics']['OR_nonrefusal']['mean'];p=s['paired']['OR']['all_sample_transitions']
  out.append(f"| {model} | {100*b:.2f} → {100*a:.2f} | {p['repaired']} / {p['baseline_refused']} | {p['lost']} / {p['baseline_full']} |")
 out+=['',
 '',
 '',
 '',
 '', '## 下一步应优先修正的实验环节','',
 '',
 '- **把SAE表示误差与方向效果分开。** 保留本轮纯重构对照；后续可比较保留原残差误差的干预方式，以及真正稀疏且模型/层匹配的字典。先验证激活稀疏性、正常行为重构保真度和干预强度，再讨论特征级保护或动态门控。',
 '','']
 return out
