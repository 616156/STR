"""Encode shared frozen text with this model's native nonthinking prefix."""
from core import *
from spec import KEY
import shutil

SHARED=ROOT/'experiment/outputs/reviewer2_qwen_20261110/shared'

def run():
    shared_protocol=read(SHARED/'protocol.json')
    freeze=read(SHARED/'protocol_freeze.json');assert freeze['frozen']
    assert sha(SHARED/'protocol.json')==freeze['protocol_sha256']
    assert sha(SHARED/'data/manifest.json')==freeze['data_manifest_sha256']
    shared_protocol={**shared_protocol,'frozen':True,'shared_freeze_sha256':sha(SHARED/'protocol_freeze.json')}
    expected=freeze['models'][KEY];assert SPEC['layer']==expected['layer'] and SPEC['match']==expected['match'] and SPEC['operation']==expected['operation']
    source_manifest=read(SHARED/'data/manifest.json');assert source_manifest['frozen']
    marker=OUT/'prepare_complete.json'
    if marker.exists():
        old=read(marker);assert old['shared_protocol_sha256']==sha(SHARED/'protocol.json')
        assert old['data_manifest_sha256']==sha(OUT/'data/manifest.json')
        return
    OUT.mkdir(parents=True,exist_ok=True);dest=OUT/'data';dest.mkdir(exist_ok=True)
    for name,digest in source_manifest['files'].items():
        source=SHARED/'data'/name;assert sha(source)==digest
        target=dest/name
        if target.exists():assert sha(target)==digest
        else:shutil.copyfile(source,target)
    replay_path=Path(source_manifest['replay_source_manifest'])
    assert sha(replay_path)==source_manifest['replay_source_manifest_sha256']
    replay=read(replay_path);t=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    manifests={}
    for split in ['train','dev']:
        record=replay[split];source=Path(record['path']);assert sha(source)==record['sha256']
        documents=rows(source);assert len(documents)==record['n_documents']
        assert [r['id'] for r in documents]==record['source_ids']
        tokens=[];metadata=[]
        for row in documents:
            digest=hashlib.sha256((row['prompt']+'\n'+row['response']).encode()).hexdigest()
            assert digest==row['text_sha256']
            sequence=chat(t,row['prompt'],row['response'])
            metadata.append({'id':row['id'],'start':len(tokens),'length':len(sequence),'text_sha256':digest})
            tokens.extend(sequence)
        segments=[torch.tensor(tokens[start:start+256],dtype=torch.int32) for start in range(0,len(tokens),256)]
        assert len(segments[-1])>1
        target=dest/('replay_train.pt' if split=='train' else 'generic_dev.pt')
        atomic_torch(target,segments)
        manifests[split]={'documents':metadata,'tokens':len(tokens),'segments':len(segments),'sha256':sha(target),'source_jsonl_sha256':record['sha256'],'no_document_or_tail_discarded':True,'enable_thinking':False}
    dump(dest/'replay_manifest.json',manifests)
    manifest={**source_manifest,'files':{name:sha(dest/name) for name in source_manifest['files']},'generic_dev_sha256':sha(dest/'generic_dev.pt'),'replay_train_sha256':sha(dest/'replay_train.pt'),'fresh_tokenizer_model':SPEC['model'],'shared_manifest_sha256':sha(SHARED/'data/manifest.json')}
    dump(dest/'manifest.json',manifest)
    from scoring import SAFETY,QWEN3
    protocol={**shared_protocol,'safety_rubric':SAFETY,'safety_judge':QWEN3,'judge_max_new_tokens':224,'model_key':KEY,'model_spec':SPEC,'shared_protocol_sha256':sha(SHARED/'protocol.json'),'replay_batch':max(4,math.ceil(manifests['train']['segments']/190)),'replay_tokens':{name:value['tokens'] for name,value in manifests.items()},'train_effective_budgets':shared_protocol['training_effective_budgets'],'support_fixed_from_F':True,'test_configs':20,'native_chat_enable_thinking':False,'target_answers_use_exact_generation_prefix':True}
    dump(OUT/'protocol.json',protocol)
    dump(marker,{'shared_protocol_sha256':sha(SHARED/'protocol.json'),'protocol_sha256':sha(OUT/'protocol.json'),'data_manifest_sha256':sha(dest/'manifest.json'),'replay_source_manifest_sha256':sha(replay_path),'counts':source_manifest['counts'],'replay':{k:{field:v[field] for field in ['tokens','segments']} for k,v in manifests.items()}})
    log(read(marker))

if __name__=='__main__':run()
