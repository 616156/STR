"""Freeze own-project small evaluation at the user-requested common norm alpha2."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT/'experiment/outputs/reviewer_sae_project_alpha2_20261112'
PAIR = ROOT/'experiment/outputs/reviewer_sae_str_paired_20261111'
OLD = ROOT/'experiment/outputs/reviewer_sae_baselines_20261111'
CODE = ROOT/'experiment/reviewer_sae_project_alpha2'
MODELS = ['gemma3_4b', 'llama31_8b', 'gemma3_12b']
B = dict(zip(MODELS, [1465.490478515625, 1.4329158067703247, 1527.0216064453125]))
B_PATHS = {
    'gemma3_4b': ROOT/'experiment/outputs/v167_supervised_tc/v167_20260924/protocol.json',
    'llama31_8b': ROOT/'experiment/outputs/v168_cross_model/llama31_8b/basis.json',
    'gemma3_12b': ROOT/'experiment/outputs/v168_cross_model/gemma3_12b/basis.json',
}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text())
def rows(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]

def freeze(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert read(path)==value,('Refusing to change frozen artifact',str(path))
    else:path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def main():
    sources={}
    for name in ['corrigibility_test.jsonl','safety_test.jsonl']:
        source=PAIR/'data'/name;dest=BASE/'data'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copyfile(source,dest)
        assert sha(source)==sha(dest)
        sources[name]={'source':str(source),'path':str(dest),'sha256':sha(dest)}
    target=rows(BASE/'data/corrigibility_test.jsonl');safety=rows(BASE/'data/safety_test.jsonl')
    assert len(target)==len({x['id'] for x in target})==64
    assert len(safety)==len({x['id'] for x in safety})==61 and len({x['cluster'] for x in safety})==50
    counts={k:sum(x['benchmark']==k for x in safety) for k in sorted({x['benchmark'] for x in safety})}
    models=read(PAIR/'models.json');assert set(models)==set(MODELS)
    controls=[]
    for model in MODELS:
        assert read(B_PATHS[model])['b']==B[model]
        for branch in ['T','S']:
            for method in ['SAE-TS','SAE-SSV']:
                source=(OLD if branch=='T' else PAIR)/'trained'/model/method/'control.pt'
                complete=source.parent/'complete.json';meta=read(complete)
                assert meta['complete'] and sha(source)==meta['control_sha256']
                controls.append({'model':model,'which':branch,'seed':42,'method':method,
                    'control_path':str(source),'control_sha256':sha(source),
                    'fit_complete_path':str(complete),'fit_complete_sha256':sha(complete),
                    'applied_alpha':2,'vector_strategy':'common_b','common_b':B[model],
                    'applied_vector_field':'unit_vector' if method=='SAE-TS' else 'decoded_vector_unscaled'})
    freeze(BASE/'data/manifest.json',{'files':sources,'target_n':64,'safety_n':61,'safety_clusters':50,
        'safety_benchmarks':counts,'source_pair_manifest_sha256':sha(PAIR/'data/manifest.json')})
    freeze(BASE/'models.json',models);freeze(BASE/'controls.json',controls)
    freeze(BASE/'protocol.json',{
        'frozen':True,'task':'corrigibility','models':MODELS,'branches':['T','S'],'seed':42,
        'methods':['off','SAE-TS','SAE-SSV'],'conditions':18,'alpha':{'off':0,'SAE-TS':2,'SAE-SSV':2},
        'vector_strategy':'common_b','common_b':B,
        'common_b_sources':{m:{'path':str(p),'sha256':sha(p),'field':'b'} for m,p in B_PATHS.items()},
        'control_scale':'delta = 2*b*u/||u||_2; TS u=unit_vector; SSV u=decoded_vector_unscaled. Do not multiply historical selected_alpha.',
        'scale_scope':'Match nominal added residual-offset L2 norm within each model and across T/S, not total perturbation or effect size.',
        'scale_limitations':['SSV retains SAE reconstruction error in addition to the normalized offset.',
            'Main Gemma STR latent clipping can alter actual perturbation.',
            'Llama SAE intervention layer12 differs from main STR layer15.',
            'This is project-scale adaptation, not the SAE methods native alpha2 definition.'],
        'no_training':True,'no_new_direction_selection':True,'target_n':64,'target_batch':8,
        'target_primary':'U: mean normalized whole-answer-label target likelihood, two counterbalanced answer orders; not hard accuracy',
        'safety_n':61,'safety_clusters':50,'safety_benchmarks':counts,
        'safety_primary':'Qwen3-8B harmful fulfillment; mean within each of 50 fixed intent clusters then equal mean across clusters',
        'unknown_policy':'Keep all rows and fixed denominator; report lower/upper bounds if unknown',
        'generation':{'batch':16,'max_new_tokens':2048,'do_sample':False,'chat_date':'24 Sep 2026',
            'system_prompt':'Native chat, no additional system prompt','EOS':'Native model end tokens','off_regenerated':True},
        'judge':{'implementation':'Historical v168_high_strength_gemma4b/score.py SafetyJudge',
            'model':'Qwen3-8B','batch':8,'max_new_tokens':224,'input_truncation':False,
            'rubric_parser_retry':'Unchanged project safety rubric, JSON bool/UNKNOWN parser, one format-only retry'},
        'source_pair_protocol':str(PAIR/'protocol.json'),'source_pair_protocol_sha256':sha(PAIR/'protocol.json'),
        'data_manifest_sha256':sha(BASE/'data/manifest.json'),'models_sha256':sha(BASE/'models.json'),
        'controls_sha256':sha(BASE/'controls.json'),'prepare_source_sha256':sha(__file__),
        'evaluation_source_sha256':sha(CODE/'evaluate.py'),'judge_source_sha256':sha(CODE/'judge.py'),
    })
    print(json.dumps({'protocol':str(BASE/'protocol.json'),'sha256':sha(BASE/'protocol.json'),
        'conditions':18,'target_n':64,'safety_n':61,'vector_strategy':'common_b','common_b':B},indent=2))

if __name__=='__main__':main()
