"""Structure-only teacher forcing and matched semantic-slot preservation."""
import torch
import torch.nn.functional as F


def structure_tokens(tokenizer,answer,marker):
    text='{"answer":"'+answer+'"}'+marker
    encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    start=len('{"answer":"');end=start+len(answer)
    mask=[not (lo<end and hi>start) for lo,hi in encoded['offset_mapping']]
    assert any(mask) and not all(mask)
    return {'text':text,'ids':encoded['input_ids'],'offsets':encoded['offset_mapping'],'structure_mask':mask,'answer_span':[start,end]}


def option_distribution(logits,option_ids):
    # Only call when options are verified distinct, exact single-token continuations.
    vals=logits.float()[...,option_ids]
    return vals.log_softmax(-1),vals.logsumexp(-1)-logits.float().logsumexp(-1)


def preservation_loss(logits,base_logq,base_logmass,option_ids):
    logq,logmass=option_distribution(logits,option_ids)
    kl=(base_logq.exp()*(base_logq-logq)).sum(-1)
    return (kl+(base_logmass-logmass).relu()).mean()


def sequence_event_logprobs(token_logprobs,lengths):
    """Full mutually exclusive option event probability, with token padding masked."""
    positions=torch.arange(token_logprobs.shape[-1],device=token_logprobs.device)
    return (token_logprobs*(positions<lengths[...,None])).sum(-1)


def representation_loss(pre_positive,pre_negative,threshold,temperature,margin):
    return (F.softplus((threshold+margin-pre_positive)/temperature)+F.softplus((pre_negative-threshold+margin)/temperature)).mean()
