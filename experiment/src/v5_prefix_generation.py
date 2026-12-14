"""Externally supplied answer-free prefix, then unrestricted greedy continuation."""
import hashlib
import torch
from transformers import LogitsProcessor
from .stop_protocol import AnswerBoundaryCriteria,first_line_result

class FixedPrefix(LogitsProcessor):
    """Only supplied prefix positions are forced; all suffix scores are untouched."""
    def __init__(self,ids,prompt_length):
        self.ids=list(ids);self.prompt_length=prompt_length
    def __call__(self,input_ids,scores):
        at=input_ids.shape[1]-self.prompt_length
        if at>=len(self.ids):return scores
        if at<0:raise ValueError('Prefix prediction before prompt boundary')
        forced=torch.full_like(scores,-torch.inf);forced[:,self.ids[at]]=0
        return forced

def split_answer_tokens(tokenizer,tokens,prefix_ids,eos_ids):
    if tokens[:len(prefix_ids)]!=prefix_ids:raise ValueError('Provided prefix not reproduced exactly')
    suffix=tokens[len(prefix_ids):]
    text=lambda x:tokenizer.decode(x,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    eos_at=next((i for i,t in enumerate(suffix) if t in eos_ids),None)
    body=suffix if eos_at is None else suffix[:eos_at]
    full=text(tokens);given=text(prefix_ids);generated=text(suffix)
    if given+generated!=full:raise ValueError('Decoded prefix/suffix concatenation differs from complete token decoding')
    return dict(provided_prefix_token_ids=prefix_ids,provided_prefix_text=given,autonomous_suffix_token_ids=suffix,autonomous_suffix_text=generated,autonomous_suffix_body_text=text(body),full_answer_token_ids=tokens,full_raw_answer_text=full,answer_token_count=len(tokens),provided_token_count=len(prefix_ids),autonomous_token_count=len(suffix),empty_suffix_text=not bool(text(body).strip()))


def prefix_records(runner,prompts,prefix,config):
    tok=runner.tokenizer;encoded=tok(prompts,return_tensors='pt',padding=True).to(runner.device);plen=encoded.input_ids.shape[1]
    ids=tok.encode(prefix,add_special_tokens=False);limit=runner.cfg['stop']['max_new_tokens']
    if not 0<len(ids)<limit:raise ValueError('Prefix must leave an autonomous suffix budget')
    if '\n' in prefix or '\r' in prefix:raise ValueError('Prefix cannot terminate the answer line')
    if tok.decode(ids,clean_up_tokenization_spaces=False)!=prefix:raise ValueError('Prefix tokenizer round trip failed')
    eos=tok.eos_token_id;eos_ids=[eos] if isinstance(eos,int) else list(eos)
    if any(t in eos_ids for t in ids):raise ValueError('Prefix includes EOS')
    if any(t in [tok.encode(a,add_special_tokens=False)[0] for a in 'ABCD'] for t in ids):raise ValueError('Prefix includes an answer token')
    criteria=AnswerBoundaryCriteria(tok,plen,len(prompts),'\n',eos_ids,limit,runner.device,'first_nonempty_line')
    with torch.inference_mode(),runner.intervene(config,active_rows=lambda:criteria.active) as state:
        runner.model.generate(**encoded,do_sample=False,max_new_tokens=limit,use_cache=True,pad_token_id=tok.pad_token_id,eos_token_id=eos,logits_to_keep=1,stopping_criteria=[criteria],logits_processor=[FixedPrefix(ids,plen)])
    rows=[]
    for i,result in enumerate(criteria.results):
        if result is None:raise RuntimeError('No completed prefix answer record')
        result=dict(result);tokens=result['raw_generated_token_ids'];parts=split_answer_tokens(tok,tokens,ids,eos_ids)
        events=[]
        for e in state['events']:
            if not e['active_rows'][i]:continue
            ev=dict(e,batch_row=i,delta_norm=e['delta_norm_per_row'][i],ablation_positive=e['ablation_positive_per_row'][i])
            ev.pop('delta_norm_per_row');ev.pop('ablation_positive_per_row')
            call=ev['call'];ev['input_position_role']='last_original_prompt' if call==0 else 'provided_prefix' if call<=len(ids) else 'autonomous_suffix'
            ev['original_padded_sequence_position']=plen-1+call
            if ev['input_position_role']=='provided_prefix':ev['provided_prefix_index']=call-1;ev['provided_prefix_token_id']=ids[call-1]
            events.append(ev)
        # Compatibility raw_generated fields refer ONLY to the model-chosen suffix.
        result.update(raw_generated_token_ids=parts['autonomous_suffix_token_ids'],raw_generated_text=parts['autonomous_suffix_text'],generated_token_count=parts['autonomous_token_count'],generated_tokens=parts['autonomous_token_count'],raw_output=parts['full_raw_answer_text'])
        active=sum(e['stop']-e['start'] for e in events);injected=sum(e['stop']-e['start'] for e in events if e['delta_norm']>0)
        rows.append(dict(**result,**parts,protocol_version='answer_line_v2_with_external_prefix',base_protocol_version='answer_line_v2',prompt_hash=hashlib.sha256(prompts[i].encode()).hexdigest(),prompt_tokens=int(encoded.attention_mask[i].sum()),padded_prompt_length=plen,original_prompt_token_ids=encoded.input_ids[i][encoded.attention_mask[i].bool()].tolist(),prefix_is_externally_supplied=True,full_budget=limit,max_autonomous_tokens=limit-len(ids),stop_generation_step_counts_given_prefix=True,intervention_events=events,hook_active_positions=active,nonzero_injection_positions=injected,physical_forward_calls=state['calls'],inactive_forward_calls=max(0,state['calls']-len(tokens))))
    return rows
