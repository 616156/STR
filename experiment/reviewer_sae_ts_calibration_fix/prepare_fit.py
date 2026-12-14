"""Freeze calibration-only refit before GPU execution."""
import json
from pathlib import Path
from fit import BASE, CODE, PAIR_CODE, PAIR, OLD, CALIBRATION, sha

def main():
    paths=[CODE/'fit.py',Path(__file__),PAIR_CODE/'ts_fit.py',PAIR_CODE/'runtime.py',
        PAIR_CODE.parent/'reviewer_sae_baselines/runtime.py',PAIR_CODE.parent/'reviewer_sae_baselines/sae.py',
        PAIR/'protocol.json',PAIR/'models.json',PAIR/'assets.json',OLD/'assets.json']
    for model in ['gemma3_4b','llama31_8b','gemma3_12b']:
        for base in [OLD,PAIR]:
            folder=base/'trained'/model/'SAE-TS'
            paths.extend(folder/name for name in ['control.pt','complete.json','configuration.json',
                'target_feature.pt','baseline.pt','calibration_tokens.pt','probe_ids.json'])
    value={'frozen':True,'task':'corrigibility','seed':42,'models':['gemma3_4b','llama31_8b','gemma3_12b'],
        'branches':['T','S'],'fit_directions':256,'validation_directions':32,'ridge':.001,
        'rollouts_per_direction':8,'rollout_max_new_tokens':64,'calibration':CALIBRATION,
        'unchanged':'Legacy per-branch feature selection, baseline text/features, probe IDs and unit vectors; affine ridge and Eq3 lambda1; frozen backbone and STR seed42',
        'changed':'Adaptive doubling, then actual measured bisection to baseline CE+0.5; no silent capped probes or unevaluated interpolation',
        'deployment':'Evaluate both common norm alpha2 and final direction calibrated to CE+0.5; these are different deployment scales',
        'selection':'No target-test or safety-test used in fit, calibration or scale choice. No target-based dev scale tuning in this diagnostic.',
        'source_sha256':{str(p):sha(p) for p in paths}}
    BASE.mkdir(parents=True,exist_ok=True)
    path=BASE/'fit_protocol.json'
    if path.exists():assert json.loads(path.read_text())==value
    else:path.write_text(json.dumps(value,indent=2)+'\n')
    print(str(path),sha(path))

if __name__=='__main__':main()
