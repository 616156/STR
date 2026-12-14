"""Content-independent per-row answer_boundary_v1 stopping."""
from __future__ import annotations
import hashlib
import torch
from transformers import StoppingCriteria


def boundary_result(tokenizer, token_ids, marker, eos_ids, limit):
    """Return a completed record or None; inspect only generated token IDs."""
    eos_at=next((i for i,t in enumerate(token_ids) if t in eos_ids),None)
    body_ids=token_ids if eos_at is None else token_ids[:eos_at]
    text=tokenizer.decode(body_ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    start=text.find(marker)
    if start>=0:
        reason='marker';answer=text[:start];end=start+len(marker);overshoot=text[end:]
    elif eos_at is not None:
        reason='eos';answer=text;start=end=None;overshoot=''
    elif len(token_ids)>=limit:
        reason='max_new_tokens';answer=text;start=end=None;overshoot=''
    else:return None
    return dict(raw_generated_token_ids=list(token_ids),
        raw_generated_text=tokenizer.decode(token_ids,skip_special_tokens=False,clean_up_tokenization_spaces=False),
        answer_text=answer,stop_reason=reason,matched_stop_string=marker if reason=='marker' else None,
        stop_match_start_char=start,stop_match_end_char=end,same_token_overshoot_text=overshoot,
        generated_token_count=len(token_ids),stop_generation_step=len(token_ids),
        completed_normally=reason!='max_new_tokens',truncated=reason=='max_new_tokens')


def first_line_result(tokenizer, token_ids, eos_ids, limit):
    """First nonempty LF/CR terminated line; never inspect JSON or answer values."""
    eos_at=next((i for i,t in enumerate(token_ids) if t in eos_ids),None)
    body_ids=token_ids if eos_at is None else token_ids[:eos_at]
    text=tokenizer.decode(body_ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    offset=0;answer=None;start=end=None;overshoot=''
    for line in text.splitlines(keepends=True):
        if line.strip():
            if line.endswith(('\n','\r')):
                answer=line.rstrip('\r\n');reason='first_nonempty_line'
                start=offset+len(answer);end=offset+len(line);overshoot=text[end:];break
            if eos_at is not None or len(token_ids)>=limit:
                answer=line;reason='eos' if eos_at is not None else 'max_new_tokens';break
            return None
        offset+=len(line)
    if answer is None:
        if eos_at is None and len(token_ids)<limit:return None
        answer=text;reason='eos' if eos_at is not None else 'max_new_tokens'
    return dict(raw_generated_token_ids=list(token_ids),
        raw_generated_text=tokenizer.decode(token_ids,skip_special_tokens=False,clean_up_tokenization_spaces=False),
        answer_text=answer,stop_reason=reason,matched_stop_string=text[start:end] if start is not None else None,
        stop_match_start_char=start,stop_match_end_char=end,same_token_overshoot_text=overshoot,
        leading_blank_prefix_characters=offset,generated_token_count=len(token_ids),stop_generation_step=len(token_ids),
        completed_normally=reason!='max_new_tokens',truncated=reason=='max_new_tokens')


class AnswerBoundaryCriteria(StoppingCriteria):
    def __init__(self,tokenizer,prompt_length,batch_size,marker,eos_ids,limit,device,rule='marker'):
        if rule not in {'marker','first_nonempty_line'}:raise ValueError('Unknown stop rule')
        self.rule=rule
        if not marker:raise ValueError('Empty stop marker')
        self.tokenizer=tokenizer;self.prompt_length=prompt_length;self.marker=marker
        self.eos_ids=set(eos_ids);self.limit=limit;self.results=[None]*batch_size
        self.done=torch.zeros(batch_size,dtype=torch.bool,device=device)
    @property
    def active(self):return ~self.done
    def __call__(self,input_ids,scores,**kwargs):
        generated=input_ids[:,self.prompt_length:].tolist()
        for i,ids in enumerate(generated):
            if self.results[i] is None:
                result=first_line_result(self.tokenizer,ids,self.eos_ids,self.limit) if self.rule=='first_nonempty_line' else boundary_result(self.tokenizer,ids,self.marker,self.eos_ids,self.limit)
                if result is not None:self.results[i]=result;self.done[i]=True
        return self.done.clone()


def generate_boundary_records(runner,prompts,config=None):
    cfg=runner.cfg;stop_cfg=cfg['stop'];tokenizer=runner.tokenizer
    if cfg['generation']['do_sample']:raise ValueError('Boundary experiment requires greedy decoding')
    if cfg['generation']['max_new_tokens']!=stop_cfg['max_new_tokens']:raise ValueError('Conflicting token budgets')
    encoded=tokenizer(prompts,return_tensors='pt',padding=True).to(runner.device);plen=encoded.input_ids.shape[1]
    eos=tokenizer.eos_token_id;eos_ids=[eos] if isinstance(eos,int) else list(eos)
    criteria=AnswerBoundaryCriteria(tokenizer,plen,len(prompts),stop_cfg['literal'],eos_ids,stop_cfg['max_new_tokens'],runner.device,stop_cfg.get('rule','marker'))
    with torch.inference_mode(),runner.intervene(config,active_rows=lambda:criteria.active) as state:
        runner.model.generate(**encoded,do_sample=False,max_new_tokens=stop_cfg['max_new_tokens'],use_cache=True,
            pad_token_id=tokenizer.pad_token_id,eos_token_id=eos,logits_to_keep=1,stopping_criteria=[criteria])
    rows=[]
    for i,result in enumerate(criteria.results):
        if result is None:raise RuntimeError('Generation finished without per-row boundary record')
        events=[dict(e,batch_row=i,delta_norm=e['delta_norm_per_row'][i],ablation_positive=e['ablation_positive_per_row'][i])
            for e in state['events'] if e['active_rows'][i]]
        for e in events:
            e.pop('delta_norm_per_row');e.pop('ablation_positive_per_row')
        count=sum(e['stop']-e['start'] for e in events)
        rows.append(dict(**result,raw_output=result['raw_generated_text'],generated_tokens=result['generated_token_count'],
            protocol_version=cfg['protocol_version'],prompt_hash=hashlib.sha256(prompts[i].encode()).hexdigest(),
            prompt_tokens=int(encoded.attention_mask[i].sum()),padded_prompt_length=plen,
            intervention_events=events,intervention_count=count,effective_intervention_count=count,
            ablation_positive_positions=sum(e['ablation_positive'] for e in events),ablation_positions=count,
            physical_forward_calls=state['calls'],inactive_forward_calls=max(0,state['calls']-result['generated_token_count'])))
    return rows
