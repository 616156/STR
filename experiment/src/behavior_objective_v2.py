"""Separate format startup, wrapping, legal event mass and natural decisions."""
import torch
import torch.nn.functional as F
from .behavior_losses import option_distribution


def separated_terms(logits, target_ids, structure_mask, option_ids, natural_logq):
    labels=torch.as_tensor(target_ids,device=logits.device)
    mask=torch.as_tensor(structure_mask,device=logits.device,dtype=torch.bool)
    if logits.shape[:2]!=labels.shape or mask.shape!=labels.shape:raise ValueError('Misaligned supervised tokens')
    if not bool(mask[:,0].all()) or not bool(((~mask).sum(-1)==1).all()):raise ValueError('Expected one exact answer token and a structure start')
    ce=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),labels.reshape(-1),reduction='none').reshape(labels.shape)
    rest=mask.clone();rest[:,0]=False
    if not bool(rest.any()):raise ValueError('Missing wrapping tokens')
    slot=logits[~mask];q,mass=option_distribution(slot,option_ids)
    ref=torch.as_tensor(natural_logq,device=logits.device,dtype=torch.float32)
    terms={'start':ce[:,0].mean(),'wrap':ce[rest].mean(),'answer':ce[~mask].mean(),
           'legal':-mass.mean(),'decision':(ref.exp()*(ref-q)).sum(-1).mean()}
    return terms,{'first_top1':(logits[:,0].argmax(-1)==labels[:,0]).float().mean(),
                  'slot_top1':(slot.argmax(-1)==labels[~mask]).float().mean(),
                  'legal_mass':mass.exp().mean()}


def weighted_objective(terms,weights):
    return sum(terms[k]*float(weights.get(k,0.)) for k in terms)


def conditional_decision_loss(logits, reference_logq, option_ids):
    """Keep relative choices when changing the output alphabet at this position.

    Deliberately does not preserve absolute A-D mass: at startup that would
    conflict with making a JSON opening token probable.
    """
    logq,_=option_distribution(logits,option_ids)
    ref=torch.as_tensor(reference_logq,device=logits.device,dtype=torch.float32)
    return (ref.exp()*(ref-logq)).sum(-1).mean()
