"""Reconstruct actual padded forward positions from fixed batch boundaries and saved tokens."""
from pathlib import Path
import collections
from transformers import AutoTokenizer
from experiment.src.v6_faithfulness_metrics import read,read_rows,dump
from experiment.src.run_v6_1_strength_alignment import OLD,CS

def costs(out):
    cfg=read(out/'protocol.json')['config'];tok=AutoTokenizer.from_pretrained(cfg['model']['path'],local_files_only=True)
    tr=read_rows(OLD/'data/train.jsonl');byid={x['sample_id']:x for x in tr};base={x['sample_id']:x for x in read_rows(OLD/'baseline/train.jsonl')}
    plen={sid:len(x['prompt_token_ids']) for sid,x in base.items()}
    ce={sid:plen[sid]+len(tok.encode(x['answers'][0],add_special_tokens=False)) for sid,x in byid.items()}
    kl={sid:plen[sid]+len(x['generated_token_ids'])-1 for sid,x in base.items()}
    def batchcost(ids,lengths,micro=4):return sum(len(ids[i:i+micro])*max(lengths[sid] for sid in ids[i:i+micro]) for i in range(0,len(ids),micro))
    def updatecost(batch,pair):
        ce_cost=sum(batchcost(ids,ce) for ids in batch.values());kl_cost=0
        if pair:
            for c,ids in batch.items():
                if c=='U':continue
                eligible=[sid for sid in ids if base[sid]['em'] and base[sid]['completed_normally']];kl_cost+=2*batchcost(eligible,kl)
        return dict(ce_padded_forward_positions=ce_cost,kl_both_branches_padded_forward_positions=kl_cost)
    result={};schedule=read(OLD/'runs/B5/42/schedule.json')
    for method in 'ABCD':
        cs=[updatecost(b,method in 'BD') for b in schedule];result[method]={k:sum(x[k] for x in cs) for k in cs[0]}
        hist=read(out/f'runs/{method}/42/history.json');result[method]['nonpadding_ce']=sum(x['ce_input_tokens'] for x in hist);result[method]['nonpadding_kl_both_branches']=sum(x['kl_both_branches_input_tokens'] for x in hist)
        assert result[method]['nonpadding_ce']<=result[method]['ce_padded_forward_positions']
    manifest=read(out/'probe_manifest.json');probeids=set(manifest['sample_ids']);probece=probekl=0
    for c in CS:
        ids=[x['sample_id'] for x in tr if x['sample_id'] in probeids and x['condition']==c];probece+=batchcost(ids,ce)
        if c!='U':probekl+=2*batchcost([sid for sid in ids if base[sid]['em'] and base[sid]['completed_normally']],kl)
    def gen(rows):
        count=0
        for c in dict.fromkeys(x['condition'] for x in rows):
            subset=[x for x in rows if x['condition']==c]
            for i in range(0,len(subset),8):
                b=subset[i:i+8];assert all(x['padded_prompt_length']==b[0]['padded_prompt_length'] for x in b)
                count+=len(b)*(b[0]['padded_prompt_length']+max(len(x['generated_token_ids']) for x in b)-1)
        return count
    dev_gen=reload_gen=identity_gen=0
    for method in 'ABCD':
        f=out/f'runs/{method}/42'
        for s in cfg['save_steps']:
            for m in [1,2]:
                rows=read_rows(f/f'dev_step{s}_m{m}.jsonl');dev_gen+=gen(rows);reload_gen+=gen([x for c in CS[:3] for x in [y for y in rows if y['condition']==c][:8]])
        for name in ['no_hook','m0']:identity_gen+=gen(read_rows(f/f'identity/{name}.jsonl'))
    temporary=[updatecost(schedule[0],m in 'BD') for m in 'ABCD']
    final=dict(definition='Executed model forward tensor positions, including left padding and finished rows retained in decoding batches; not FLOPs. Cached decoding counts only newly evaluated positions.',formal_training=result,formal_gradient_probes=dict(n=40,ce_padded_forward_positions=40*probece,kl_both_branches_padded_forward_positions=40*probekl),formal_generation=dict(full_dev_padded_forward_positions=dev_gen,reload_padded_forward_positions=reload_gen,no_hook_and_m0_padded_forward_positions=identity_gen),precheck=dict(temporary_updates=8,ce_padded_forward_positions=2*sum(x['ce_padded_forward_positions'] for x in temporary),kl_both_branches_padded_forward_positions=2*sum(x['kl_both_branches_padded_forward_positions'] for x in temporary),gradient_probes=8,probe_ce_padded_forward_positions=8*probece,probe_kl_both_branches_padded_forward_positions=8*probekl,mask_kl_identity_checks='Extra bounded engineering forwards logged separately in precheck; not counted here'))
    dump(out/'forward_costs.json',final);return final
