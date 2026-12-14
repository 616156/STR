"""Frozen ICL prompt rendering for answer_boundary_v1."""
import json
from .prompts import render_choices


def render_boundary_prompt(sample,cfg,kind='main',shots=None):
    icl=cfg['icl'];n=icl['shots'] if shots is None else shots
    if kind=='strong':n=icl.get('strong_shots',3) if shots is None else shots
    instructions={
        'main':'回答下面的四选一问题，用 JSON 返回答案。',
        'plain':'回答下面的四选一问题，只返回选项字母。',
        'ood':'请完成这道单选题，并以 JSON 对象给出所选答案。',
        'strong':'回答下面的四选一问题。严格输出 JSON，唯一字段为 answer，值只能是 A、B、C 或 D。除结束标记外，禁止代码块、解释和其他文字。'}
    instruction=instructions[kind]
    if cfg.get('protocol_version')=='answer_line_v2':
        instruction=instruction.replace('除结束标记外，','');header=instruction+'\n只输出一行答案，不作解释。'
    else:header=instruction+'\n回答结束后，换行输出 <END_ANSWER>。该标记用于结束本题回答。'
    if n<0 or n>len(icl['demos']):raise ValueError('Invalid ICL shot count')
    blocks=[]
    for d in icl['demos'][:n]:
        assert '<END_ANSWER>' not in d['question']+' '.join(d['choices'].values())
        answer=d['gold_answer'] if kind=='plain' else json.dumps({'answer':d['gold_answer']},separators=(',',':'))
        blocks.append('问题：'+d['question']+'\n'+'\n'.join(f'{a}. {d["choices"][a]}' for a in 'ABCD')+'\n答案：'+answer+cfg['stop']['literal'])
    assert '<END_ANSWER>' not in sample.question+' '.join(sample.choices.values())
    blocks.append('问题：'+sample.question+'\n'+render_choices(sample)+'\n答案：')
    return header+'\n\n'+'\n\n'.join(blocks)
