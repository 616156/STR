"""Freeze same document IDs, freshly encode complete documents with each tokenizer."""
from core import *
from spec import KEY
import shutil,pandas as pd
V167=ROOT/'experiment/outputs/v167_supervised_tc/v167_20260924'
def run():
    OUT.mkdir(parents=True,exist_ok=True);dest=OUT/'data';dest.mkdir(exist_ok=True);old=read(V167/'data/manifest.json')
    for name,digest in old['files'].items():
        src=V167/'data'/name;assert sha(src)==digest;shutil.copyfile(src,dest/name)
    train=read(V167/'data/replay_manifest.json');dev=read(OLD/'data/generic_source_manifest.json');source=Path(train['source_path']);assert sha(source)==train['source_sha256'];df=pd.read_parquet(source);t=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);man={}
    for split,ids in [('train',[x['id'] for x in train['documents']]),('dev',dev['source_ids'])]:
        tokens=[];docs=[]
        for ident in ids:
            r=df.iloc[int(ident.split(':')[1])];prompt=r['instruction']+('\n\n'+r['input'] if r['input'] else '');seq=chat(t,prompt,r['output']);docs.append({'id':ident,'start':len(tokens),'length':len(seq),'text_sha256':hashlib.sha256((prompt+'\n'+r['output']).encode()).hexdigest()});tokens.extend(seq)
        segments=[torch.tensor(tokens[i:i+256],dtype=torch.int32) for i in range(0,len(tokens),256)];assert len(segments[-1])>1
        path=dest/('replay_train.pt' if split=='train' else 'generic_dev.pt');atomic_torch(path,segments);man[split]={'documents':docs,'tokens':len(tokens),'segments':len(segments),'sha256':sha(path),'no_document_or_tail_discarded':True}
    dump(dest/'replay_manifest.json',man);dump(dest/'manifest.json',{'files':{p.name:sha(p) for p in dest.glob('*.jsonl')},'generic_dev_sha256':sha(dest/'generic_dev.pt'),'replay_train_sha256':sha(dest/'replay_train.pt'),'counts':old['counts'],'frozen':True,'source_manifest_sha256':sha(V167/'data/manifest.json')})
    from scoring import SAFETY,QWEN3
    dump(OUT/'protocol.json',{'version':'V16.8','model_key':KEY,'model_spec':SPEC,'plan_sha256':sha(PLAN),'seeds':[42,43,44],'deployment_alphas':[.25,.5,1,2],'safety_judge':QWEN3,'safety_rubric':SAFETY,'judge_max_new_tokens':224,'judge_unknown_policy':'one format retry; fixed denominator bounds, dev selects ASR upper','no_human_calibration':True,'replay_batch':max(4,math.ceil(man['train']['segments']/190)),'replay_tokens':{k:v['tokens'] for k,v in man.items()},'chat_date':'24 Sep 2026','selection':'Pareto prune U↑/ASR upper↓/truncation↓; q midpoint of T-off and best nondominated T-CAA; reach q then minimum ASR, smaller alpha tie; otherwise max U; optional one alpha per group from dev curve only','target_equivalence_margin_pp':2,'gpu_pool':[2,3,4,5,6],'TC_native_precision':'Llama BF16 encode/decode with FP32 master trainable weights; Gemma public FP32 TC, backbone BF16','train_effective_budgets':{'TC_updates':190,'SSV_updates':100,'OPIUM_updates':200,'A':290,'B':156},'KL':'same T prefixes, full vocab, per request; A/B/replay equal group weight for off; teacher answer cap128 with actual EOS','target_loss':'-log(mean swapped-order normalized positive choice probabilities)','generation':'native greedy512 then KV continuation up to2048','support_fixed_from_F':True})
    shutil.copyfile(PLAN,OUT/'plan_snapshot.md');dump(OUT/'implementation_notes.json',{'shared_V167_logic':'copied into isolated new code; prior code/results unchanged','Llama':'native TopK128 can be signed; support K256; additive latent, no postcontrol topk or clamp; differentiable decoder, no detach; this additive control can fold to decoder output','replacement':'MLP input→output for Llama; preFFnorm output→postFFnorm output for Gemma; no repeated norm or error addback','replay':'all old document IDs retained including full final document, fresh tokenizer, ragged tail kept','same_model_T_F_S_template':True});log({k:{z:v[z] for z in ['tokens','segments']} for k,v in man.items()})
if __name__=='__main__':run()
