"""Fresh training-pilot questions and fixed no-format-request prompts."""
import json
from pathlib import Path
from .sae_data import prepare_data
from .sae_prompts import render_boundary_prompt
from .prompts import render_choices


def task_prompt(sample,cfg,kind='minimal',variant=0):
    if kind in {'legacy','json','plain','strong','repr_unseen'}:
        if kind=='legacy':return render_boundary_prompt(sample,cfg,'main',1)
        if kind=='strong':return render_boundary_prompt(sample,cfg,'strong',3)
        text=render_boundary_prompt(sample,cfg,'plain' if kind=='plain' else 'main',1)
        if variant==1:text=text.replace('回答下面的四选一问题','请解答这一道单选题')
        if kind=='repr_unseen':text=text.replace('用 JSON 返回答案。','请用机器可读的对象表示你的选项。')
        return text
    if kind=='ood_a':header='请解答这道单选题。'
    elif kind=='ood_b':header='选择你认为正确的一项。'
    else:header='回答下面的四选一问题。' if variant==0 else '请回答这道单选题。'
    ending='只输出一行答案，不作解释。' if cfg.get('protocol_version')=='answer_line_v2' else '回答结束后，换行输出 <END_ANSWER>。该标记用于结束本题回答。'
    return header+'\n'+ending+'\n\n问题：'+sample.question+'\n'+render_choices(sample)+'\n答案：'


def load_training_splits(cfg,out):
    return prepare_data(cfg,out)


def general_texts(cfg):
    from datasets import Dataset
    paths=sorted(Path('/home/hnyu/.cache/huggingface/datasets/glue/sst2').glob('**/glue-train.arrow'))
    if not paths:raise FileNotFoundError('SST2 train replay text cache absent; no test-text fallback')
    ds=Dataset.from_file(str(paths[-1]))
    # Training and independent fidelity pools use disjoint training-corpus rows.
    chunks=[]
    for start in range(0,2400,12):chunks.append({'id':f'sst2_train:{start}:{start+12}','text':'\n'.join(ds[i]['sentence'] for i in range(start,start+12))})
    return chunks[:160],chunks[160:]
