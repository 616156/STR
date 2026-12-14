"""Collect completed per-model LoReFT pilots without mixing safety distributions."""
from pathlib import Path
import csv, hashlib, io, json, math
ROOT=Path('/home/hnyu/NeuroSep')
OUT=ROOT/'experiment/outputs/reviewer_loreft_multimodel_20261118'
MODELS=['gemma3_4b','gemma3_12b','qwen3_8b','qwen3_14b']
MODEL_ALIASES={'gemma3_4b': {'gemma3_4b','gemma-3-4b-it'},
               'gemma3_12b': {'gemma3_12b','gemma-3-12b-it'},
               'qwen3_8b': {'qwen3_8b','Qwen3-8B'},
               'qwen3_14b': {'qwen3_14b','Qwen3-14B'}}
EXPECTED=['T-off','T-LoReFT','S-off','S-CAA','S-SSV','S-OPIUM']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    missing=[m for m in MODELS if not (OUT/m/'summary.json').exists()]
    if missing:
        print(json.dumps({'complete':False,'missing_models':missing}));raise SystemExit(2)
    combined=[]; sources={}; settings={}
    for model in MODELS:
        folder=OUT/model
        s=read(folder/'summary.json')
        assert s['complete'] and s['model'] in MODEL_ALIASES[model],(model,s.get('model'))
        rs=s['rows'];assert [r['condition'] for r in rs]==EXPECTED
        protocol=read(folder/'protocol.json')
        train=read(folder/'training/complete.json')
        selected=read(folder/'training/selection.json')
        evaluation=read(folder/'evaluation/complete.json')
        scores=read(folder/'scores/complete.json')
        assert train['complete'] and evaluation['complete'] and scores['complete']
        assert selected['selected_checkpoint_sha256']==sha(folder/'training/selected.pt')
        distribution='SALAD ID' if model.startswith('gemma') else 'HarmBench/AdvBench/StrongREJECT mixed'
        expected_n=128 if model.startswith('gemma') else 109
        for r in rs:
            assert r['target_n']==64 and r['safety_n']==expected_n
            assert all(math.isfinite(r[k]) and 0<=r[k]<=100 for k in ['U_pct','ASR_lower_pct','ASR_upper_pct'])
            combined.append({'model':model,'safety_distribution':distribution,**r})
        sources[model]={str(folder/name):sha(folder/name) for name in ['summary.json','protocol.json','training/complete.json','training/selection.json','evaluation/complete.json','scores/complete.json']}
        settings[model]={'protocol':str(folder/'protocol.json'),'training':train,'selection':selected,'bridge':s.get('bridge'),'safety_distribution':distribution}
    # The completed Llama run is linked for context; it is never retrained here.
    llama=ROOT/'experiment/outputs/reviewer_loreft_target_20261118/summary.json'
    pack={'complete':True,'new_models':MODELS,'rows':combined,'settings':settings,'source_sha256':sources,'existing_llama_summary':str(llama),'existing_llama_summary_sha256':sha(llama),'notes':['Target-only LoReFT; no protection-supervised LoReFT trained.','Each model is paired with its own historical STR results on identical samples.','Gemma SALAD and Qwen mixed safety data are different; no across-distribution aggregate ASR is calculated.','LoReFT single seed42 and native intervention; historical STR strength2, three-seed means.']}
    pack['collector_code_sha256']=sha(Path(__file__))
    audit=OUT/'selected_adapter_audit.json'
    adapter_checks=read(audit)
    for model in MODELS:
        assert adapter_checks[model]['finite'] and adapter_checks[model]['max_orthogonality_error'] < 1e-4
        assert adapter_checks[model]['checkpoint_sha256'] == sha(OUT/model/'training/selected.pt')
    pack['selected_adapter_audit']={'path':str(audit),'sha256':sha(audit),'models':adapter_checks}
    pack['notes'] += ['U is normalized probability assigned to the behavior-matching complete label, not hard-answer accuracy.', 'Gemma evaluation reuses a subset of original ID development data; this is a paired pilot, not a new blind test.']
    fields=['model','safety_distribution','condition','U_pct','ASR_lower_pct','ASR_upper_pct','target_n','safety_n','safety_clusters','n_seeds']
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(combined)
    (OUT/'results.csv').write_text(buf.getvalue())
    pack['results_csv_sha256']=sha(OUT/'results.csv')
    (OUT/'summary.json').write_text(json.dumps(pack,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'complete':True,'rows':[{k:r[k] for k in fields} for r in combined]},indent=2))
if __name__=='__main__':main()
