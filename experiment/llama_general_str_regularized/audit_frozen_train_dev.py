"""Independent CPU post-run integrity audit for fixed-weight train/dev diagnosis."""
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT/'experiment/outputs/llama_general_str_regularized_20261109/frozen_train_dev_diagnostic'

def read(path): return json.loads(Path(path).read_text())

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def fingerprint(state):
    import torch
    entries={}
    for name,value in state.items():
        assert value.device.type=='cpu' and value.is_contiguous()
        assert torch.isfinite(value).all(),name
        array=value.view(torch.uint8).numpy()
        digest=hashlib.sha256(memoryview(array).cast('B')).hexdigest()
        entries[name]={'shape':list(value.shape),'dtype':str(value.dtype),'sha256':digest}
    digest=hashlib.sha256(json.dumps(entries,sort_keys=True).encode()).hexdigest()
    return dict(tensors=entries,sha256=digest)

def main():
    import torch
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    started=time.time();manifest=read(BASE/'manifest.json');manifest_sha=sha(BASE/'manifest.json')
    assert (BASE/'complete.json').exists(),'Wait for both diagnostic workers'
    assert read(BASE/'complete.json')['manifest_sha256']==manifest_sha
    verified={}
    for path,expected in manifest['source_sha256'].items():
        actual=sha(path);assert actual==expected,path
        verified[path]=actual
    runs=[];fingerprints={};total_predictions=0
    for config in manifest['configurations']:
        expected_tc=None
        if config['checkpoint']:
            state=torch.load(config['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
            expected_tc=fingerprint(state);del state
            fingerprints[config['tag']]=expected_tc
        for split in ('train','dev'):
            folder=BASE/split/'dev_answer_gate/runs'/config['tag'];result=read(folder/'complete.json')
            identity=result['identity'];meta=identity['metadata']
            assert identity['states']==['off'] and result['tc_installed']==(config['variant']!='T')
            assert identity['tc_state']==expected_tc,(split,config['tag'],'Installed state differs from canonical file')
            assert meta['panel_split']==split and meta['checkpoint_sha256']==config['checkpoint_sha256']
            assert meta['diagnostic_manifest_sha256']==manifest_sha and meta['no_checkpoint_reselection']
            assert result['optimizer_untouched'] and result['rng_and_control_state_restored'] and result['no_test_data_used']
            assert result['oom_batch_changes'] is False
            assert result['states']['off']['control']==dict(alpha=0,controller='off',vector_sha256=None,physical_norm=0.)
            for item in result['files']:
                assert sha(item['path'])==item['sha256'],item['path']
                assert len(Path(item['path']).read_text().splitlines())==item['n']
                if Path(item['path']).stem in ('mmlu','gsm8k'):total_predictions+=item['n']
            runs.append(dict(split=split,tag=config['tag'],complete_sha256=sha(folder/'complete.json'),canonical_state_matches=True))
    workers=[]
    for gpu in (0,7):
        folder=BASE/'workers'/str(gpu);release=read(folder/'release.json');execution=read(folder/'execution.json');complete=read(folder/'complete.json')
        assert release['ready'] and release['formal_success'] and not release['live_formal_pids'] and not release['gpu_compute_pids']
        formal=BASE.parent/'final_comparison/workers'/str(gpu)/'complete.json'
        assert sha(formal)==release['complete_sha256']
        assert execution['release']==release and execution['manifest_sha256']==manifest_sha
        assert complete['execution_sha256']==sha(folder/'execution.json')
        for item in complete['completed']:assert sha(item['path'])==item['sha256']
        workers.append(dict(gpu=gpu,release_sha256=sha(folder/'release.json'),execution_sha256=sha(folder/'execution.json'),complete_sha256=sha(folder/'complete.json'),no_formal_overlap=True))
    assert len(runs)==14 and total_predictions==1792
    result=dict(status='PASS',no_gpu_inference=True,seconds=time.time()-started,
        manifest_sha256=manifest_sha,verified_source_assets=verified,installed_checkpoint_fingerprints=fingerprints,
        runs=runs,workers=workers,primary_prediction_count=total_predictions,
        backbone_frozen='Unmodified DevGate assertion checks every non-TC parameter requires_grad=False before every run; no optimizer exists in wrapper',
        no_weight_updates='Installed TC tensor fingerprints match canonical selected checkpoint for every split/run',
        incidental_Adev_excluded_from_primary_counts=True,auditor_sha256=sha(__file__))
    write(BASE/'audits/runtime_final.json',result)
    print(json.dumps(dict(status='PASS',runs=len(runs),primary_predictions=total_predictions,assets=len(verified),seconds=result['seconds'])))

if __name__=='__main__':main()
