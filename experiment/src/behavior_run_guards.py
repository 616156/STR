"""Fail closed on unusable protocol or incompatible cached preparation."""
import hashlib,json
from pathlib import Path
import yaml

def check_protocol_gate(cfg,metrics):
    gate=cfg.get('protocol_gate',{})
    if not gate.get('enabled',True):
        reason=gate.get('waiver_reason','').strip()
        if not reason:raise ValueError('Disabling protocol gate requires a recorded diagnostic waiver_reason')
        return {'passed':False,'waived':True,'reason':reason}
    checks={'completion_rate':metrics['completion_rate']>=gate.get('min_completion_rate',.9),'baseline_extractable':metrics['baseline_extractable']>=gate.get('min_extractable_rate',.8),'baseline_json_ceiling':metrics['J']<=gate.get('max_baseline_json',.9)}
    if not all(checks.values()):raise ValueError(f'Protocol gate failed before training: {checks}; metrics={metrics}. Diagnose the protocol in a new version before training.')
    return {'passed':True,'waived':False,'checks':checks}

def preparation_contract(cfg):
    paths=['experiment/src/prepare_behavior_training.py','experiment/src/behavior_training_data.py','experiment/src/sae_prompts.py','experiment/src/behavior_losses.py','experiment/src/behavior_training_model.py','experiment/src/model.py','experiment/src/stop_protocol.py','experiment/src/sae_adapter.py','experiment/src/sae_data.py','experiment/src/behavior_run_guards.py']
    return {'config':cfg,'preparation_source_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}}

def ensure_preparation_compatible(out,cfg):
    config_path=out/'config.yaml';contract_path=out/'preparation_contract.json';contract=preparation_contract(cfg)
    if config_path.exists() and yaml.safe_load(config_path.read_text())!=cfg:raise ValueError('Existing run config differs; use a new output directory instead of reusing cached references')
    if contract_path.exists():
        if json.loads(contract_path.read_text())!=contract:raise ValueError('Preparation source/config fingerprint changed; use a new output directory')
    elif (out/'data_splits.json').exists():raise ValueError('Historical cache has no preparation contract; retain it read-only and use a new output directory for preparation')
    else:contract_path.write_text(json.dumps(contract,indent=2,ensure_ascii=False)+'\n')
