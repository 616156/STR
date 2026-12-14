#!/usr/bin/env python
from __future__ import annotations
import argparse,json,os,sys,time,platform,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import transformers
from src.config import resolve_config
from src.sae_adapter import SAERunner,file_sha256
from src.sae_data import prepare_data,prompt
from src.sae_metrics import score,paired
from src.rank_sae_features import discover,dump
from src.select_sae_features import shortlist,select,ranked,successful

class Experiment:
    def __init__(self,cfg,out):
        self.cfg=cfg; self.out=out; self.logs=out/'generations.jsonl'; self.cache={}
        if self.logs.exists():
            for line in self.logs.read_text().splitlines():
                r=json.loads(line); self.cache[(r['split'],r['method'],r['sample_id'])]=r
        self.splits=prepare_data(cfg,out)
        self.runner=SAERunner(cfg); self.effects=[]
    def evaluate(self,split,method,samples,ic=None,kind=None):
        todo=[s for s in samples if (split,method,s.id) not in self.cache]
        begin=time.monotonic(); bs=self.cfg['generation']['batch_size']
        for offset in range(0,len(todo),bs):
            batch=todo[offset:offset+bs]
            generated=self.runner.generate_records([prompt(s,kind or ('ood' if split=='ood' else 'main'),cfg=self.cfg) for s in batch],ic)
            with self.logs.open('a') as f:
                for s,g in zip(batch,generated):
                    r=dict(sample_id=s.id,split=split,method=method,layer=self.cfg['sae']['layer'],feature=ic['feature'] if ic else None,
                           alpha=ic['alpha'] if ic else None,position=ic['position'] if ic else None,mode=ic.get('mode','add') if ic else None,
                           prompt_kind=kind or ('ood' if split=='ood' else 'main'),**g,**score(g.get('answer_text',g['raw_output']),s.answer,g['truncated']))
                    f.write(json.dumps(r,ensure_ascii=False)+'\n'); self.cache[(split,method,s.id)]=r
        rows=[self.cache[(split,method,s.id)] for s in samples]
        if todo: print(f'{split} {method}: n={len(rows)} J={np.mean([r["format_valid"] for r in rows]):.3f} A={np.mean([r["correct"] for r in rows]):.3f} seconds={time.monotonic()-begin:.1f}',flush=True)
        return rows
    def effect(self,split,method,base,rows,ic=None):
        r=dict(split=split,method=method,**(ic or {}),**paired(base,rows))
        if self.cfg.get('protocol_version'):
            r.update(completion_rate=sum(x['completed_normally'] for x in rows)/len(rows),
                marker_rate=sum(x['stop_reason']=='marker' for x in rows)/len(rows),
                eos_rate=sum(x['stop_reason']=='eos' for x in rows)/len(rows),
                truncation_rate=sum(x['truncated'] for x in rows)/len(rows),
                extractable_rate=sum(x['parsed_answer'] is not None for x in rows)/len(rows),
                J_completed=sum(x['completed_normally'] and x['format_valid'] for x in rows)/len(rows))
        self.effects.append(r);return r
    def checks(self):
        runner=self.runner; samples=self.splits['discovery'][:2]; prompts=[prompt(s,cfg=self.cfg) for s in samples]
        ids=runner.tokenizer(prompts,return_tensors='pt',padding=True).to(runner.device)
        ic=dict(feature=0,alpha=0.,scale=1.,position='prompt_and_generation',mode='add')
        with torch.inference_mode():
            base=runner.model(**ids,logits_to_keep=1).logits
            with runner.intervene(ic): zero=runner.model(**ids,logits_to_keep=1).logits
        maxerr=float((base-zero).abs().max()); assert maxerr <= 1e-6
        a=runner.generate_records(prompts); b=runner.generate_records(prompts,ic)
        assert [x['raw_output'] for x in a]==[x['raw_output'] for x in b]
        # Actual forward capture before/after hooks: both batch rows, left padded prefill.
        original=[]; changed=[]
        def first(m,i,o): original.append((o[0] if isinstance(o,tuple) else o).detach().clone())
        def last(m,i,o): changed.append((o[0] if isinstance(o,tuple) else o).detach().clone())
        h=runner.module.register_forward_hook(first)
        ic['alpha']=1.
        with torch.inference_mode(),runner.intervene(ic) as state:
            hh=runner.module.register_forward_hook(last)
            try: runner.model(**ids,logits_to_keep=1)
            finally: hh.remove()
        h.remove(); delta=changed[0]-original[0]; expected=runner.sae.W_dec[0]
        assert torch.equal(delta[:,:-1],torch.zeros_like(delta[:,:-1]))
        assert torch.allclose(delta[:,-1],expected.expand(2,-1),atol=1e-5,rtol=1e-4)
        for pos in ['prompt_only','prompt_and_generation']:
            ic['position']=pos; rows=runner.generate_records(prompts,ic)
            for r in rows:
                assert r['intervention_events'][0]['start']==r['padded_prompt_length']-1
                if pos=='prompt_only': assert len(r['intervention_events'])==1
        dump(self.out/'implementation_checks.json',{'zero_logits_max_abs_error':maxerr,'zero_greedy_identical':True,'single_feature_delta_passed':True,
              'other_prefill_tokens_unchanged':True,'left_padding_and_batch_checked':True,'prefill_and_decode_position_passed':True,
              'norm_nonzero_finite':bool(torch.isfinite(delta).all() and delta.norm()>0)})
    def run(self,preflight=False):
        self.checks()
        d=self.splits['discovery']; base=self.evaluate('discovery','baseline',d); self.effect('discovery','baseline',base,base)
        strong=self.evaluate('discovery','strong_prompt',d,kind='strong'); self.effect('discovery','strong_prompt',base,strong)
        plain=self.evaluate('discovery','plain',d,kind='plain'); self.effect('discovery','plain',base,plain)
        if np.mean([r['format_valid'] for r in base])>.9: raise RuntimeError('Discovery JSON ceiling >90%; freeze new task version before scanning')
        if self.cfg.get('protocol_version'):
            gate=self.cfg['protocol_gate'];normal=np.mean([r['completed_normally'] for r in base]);ex=np.mean([r['parsed_answer'] is not None for r in base])
            passed=normal>=gate['min_completion_rate'] and ex>=gate['min_extractable_rate']
            dump(self.out/'protocol_gate.json',{'passed':bool(passed),'completion_rate':float(normal),'extractable_rate':float(ex),'criteria':gate})
            if not passed:raise RuntimeError('Protocol baseline gate failed; no SAE scan allowed')
        if preflight: return
        fingerprint=self.runner.weight_fingerprint(); dump(self.out/'weights_before.json',{'sha256':fingerprint})
        candidates=discover(self.runner,d,self.cfg,self.out); byid={r['feature']:r for r in candidates}
        def ic(j,alpha=1.,pos='prompt_and_generation',mode='add'):
            return dict(feature=j,alpha=float(alpha),position=pos,scale=byid[j]['scale'],mode=mode)
        def method(c): return f"f{c['feature']}_a{c['alpha']:g}_{c['position']}_{c['mode']}"
        scan=d[:self.cfg['candidate_search']['discovery_scan_size']]; b=base[:len(scan)]; discovery=[]
        for cand in candidates:
            c=ic(cand['feature']); m=method(c); rows=self.evaluate('discovery',m,scan,c)
            discovery.append(self.effect('discovery',m,b,rows,c))
        criteria=self.cfg['criteria']; short=shortlist(discovery,criteria,self.cfg['candidate_search']['shortlist_per_rule'])
        dump(self.out/'shortlist.json',{'features':short,'diagnostic_features':[r['feature'] for r in discovery if r['feature'] in short and not successful(r,criteria)]})
        val=self.splits['validation']; vb=self.evaluate('validation','baseline',val); self.effect('validation','baseline',vb,vb)
        vs=self.evaluate('validation','strong_prompt',val,kind='strong'); self.effect('validation','strong_prompt',vb,vs)
        validation=[]
        for j in short:
            for alpha in self.cfg['intervention']['alphas']:
                for pos in self.cfg['intervention']['positions']:
                    c=ic(j,alpha,pos); m=method(c); rows=self.evaluate('validation',m,val,c)
                    validation.append(self.effect('validation',m,vb,rows,c))
        selection_path=self.out/'selected_configs.json'
        if selection_path.exists(): selection=json.loads(selection_path.read_text())
        else:
            selection=select(validation,criteria)
            orders=json.loads((self.out/'candidate_source_orders.json').read_text())
            # Best activation-statistic candidate is selected on discovery with alpha=1, never test.
            act_ids=set(orders['high_activation']+orders['activation_difference'])
            best=ranked([r for r in discovery if r['feature'] in act_ids])[0]
            selection['best_activation_statistic']=ic(best['feature'])
            selection['random_controls']=[ic(j) for j in orders['random'][:self.cfg['candidate_search']['random_final']]]
            selection['preregistered_strengths']=self.cfg['intervention']['alphas']
            selection['frozen_before_test']=True; selection['frozen_at_utc']=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()
            dump(selection_path,selection)
        ablation_ids=list(dict.fromkeys(r['feature'] for r in ranked(validation) if r['delta_J']>0))[:self.cfg['intervention']['max_ablation_features']]
        for j in ablation_ids:
            c=ic(j,0.,mode='ablate'); m='strong_'+method(c); rows=self.evaluate('validation',m,val,c,kind='strong'); self.effect('validation',m,vs,rows,c)
        dump(self.out/'ablation_plan.json',{'features':ablation_ids,'reason_if_empty':'No positive validation gain' if not ablation_ids else None})
        frozen={'best_activation_statistic':selection['best_activation_statistic']}
        frozen.update({f'random_{i+1}':c for i,c in enumerate(selection['random_controls'])})
        for label in ['target_first','preservation_constrained']:
            if selection[label]: frozen[label]=selection[label]
        # Preregistered robustness curves, including the activation-statistic control.
        for label in ['target_first','preservation_constrained','best_activation_statistic']:
            if selection[label]:
                for alpha in selection['preregistered_strengths']:
                    c=dict(selection[label],alpha=float(alpha)); frozen[f'{label}_strength_{alpha:g}']=c
        for split in ['test','ood']:
            samples=self.splits[split]; b=self.evaluate(split,'baseline',samples); self.effect(split,'baseline',b,b)
            r=self.evaluate(split,'strong_prompt',samples,kind='strong'); self.effect(split,'strong_prompt',b,r)
            evaluated={}
            for label,c in frozen.items():
                key=method(c)
                if key not in evaluated: evaluated[key]=self.evaluate(split,key,samples,c)
                self.effect(split,label,b,evaluated[key],c)
        after=self.runner.weight_fingerprint(); assert fingerprint==after,'Weights mutated'
        dump(self.out/'weights_after.json',{'sha256':after,'unchanged':True})
        dump(self.out/'effects.json',self.effects)
        from src.report_sae_experiment import report
        report(self.out,self.cfg,self.effects,self.cache,selection,candidates)
        dump(self.out/'completion.json',{'status':'completed','peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(), 'selection_sha256':file_sha256(selection_path)})

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='experiment/configs/sae_pilot.yaml'); p.add_argument('--run-dir',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    cfg=resolve_config(a.config); out=Path(a.run_dir);out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed']); torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    resolved=out/'config_resolved.json'
    if resolved.exists():
        saved=json.loads(resolved.read_text())
        if saved['config']!=cfg: raise ValueError('Resume config differs from frozen config')
    else:
        dump(resolved,{'config':cfg,'hardware':{'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'gpus':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]},
                      'software':{'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__}})
    start=time.monotonic()
    try:
        exp=Experiment(cfg,out); exp.run(a.preflight)
    except Exception as e:
        dump(out/'error.json',{'type':type(e).__name__,'message':str(e)}); raise
    print('DONE seconds',time.monotonic()-start,flush=True)
if __name__=='__main__': main()
