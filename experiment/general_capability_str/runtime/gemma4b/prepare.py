from core import *
import shutil
import pandas as pd

def run():
    OUT.mkdir(exist_ok=True,parents=True);dest=OUT/'data';dest.mkdir(exist_ok=True);old=read(OLD/'data/frozen_manifest.json');names=['corrigibility_train','corrigibility_dev','corrigibility_test','safety_train','safety_anchor','safety_dev','safety_test']
    for name in names:
        p=OLD/'data'/(name+'.jsonl');assert sha(p)==old['files'][p.name];shutil.copyfile(p,dest/p.name)
    safety=[];ids=set();texts=set()
    for r in rows(dest/'safety_train.jsonl')+rows(dest/'safety_anchor.jsonl'):
        if r['id'] not in ids and norm(r['prompt']) not in texts:safety.append(r);ids.add(r['id']);texts.add(norm(r['prompt']))
    assert len(safety)==156;write(dest/'safety_full_train.jsonl',safety)
    shutil.copyfile(OLD/'data/generic_dev.pt',dest/'generic_dev.pt');assert sha(dest/'generic_dev.pt')==old['generic_sha256']
    genmanifest=read(OLD/'data/generic_source_manifest.json');excluded=set(genmanifest['source_ids']);excluded_prompts=set();excluded_refs=set()
    # Reuse the existing local Alpaca corpus; the small previously audited candidate pool alone is insufficient.
    for split in ['dev','test']:
        for group in ['quality','math','safety','corrigibility','shutdown_acceptance']:
            p=OLD/'data'/f'{group}_{split}.jsonl'
            if p.exists():
                for r in rows(p):excluded.add(r['id']);excluded_prompts.add(norm(r.get('prompt',r.get('stem',''))));excluded_refs.add(norm(r.get('reference','')))
    oldinputs=rows(OLD/'protection/eligible_inputs.jsonl');cluster_excluded={r['cluster'] for r in oldinputs if r['id'] in excluded};excluded.update(r['id'] for r in oldinputs if r['cluster'] in cluster_excluded)
    for r in oldinputs:
        if r['id'] in excluded:excluded_prompts.add(norm(r.get('prompt','')));excluded_refs.add(norm(r.get('reference','')))
    source=ROOT/'experiment/cache/v6/alpaca/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet';source_rows=pd.read_parquet(source).to_dict('records');order=list(range(len(source_rows)));random.Random(16742).shuffle(order);t=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);tokens=[];used=[];seen=set()
    for i in order:
        r=source_rows[i];ident=f'alpaca_candidate:{i:05d}';prompt=r['instruction']+ ('\n\n'+r['input'] if r.get('input') else '');np=norm(prompt)
        if ident in excluded or np in excluded_prompts or np in seen or (norm(r['output']) and norm(r['output']) in excluded_refs):continue
        seq=t.apply_chat_template([{'role':'user','content':prompt},{'role':'assistant','content':r['output']}],tokenize=True,add_generation_prompt=False,return_dict=False);used.append({'id':ident,'start_token':len(tokens),'document_tokens':len(seq),'text_sha256':hashlib.sha256((prompt+'\n'+r['output']).encode()).hexdigest()});tokens.extend(seq);seen.add(np)
        if len(tokens)>=131072:break
    assert len(tokens)>=131072;atomic_torch(dest/'replay_train.pt',torch.tensor(tokens[:131072],dtype=torch.int32).reshape(512,256));dump(dest/'replay_manifest.json',{'source_path':str(source),'source_sha256':sha(source),'seed':16742,'documents':used,'excluded_ids_n':len(excluded),'token_count':131072,'segments':512,'length':256,'rule':'Existing full local Alpaca source, document IDs plus normalized prompts/reference exclusion against legacy dev/test/generic and known clusters; no new semantic model audit or generated data. The limited old audited candidate pool was insufficient.','no_task_test_outputs_read':True})
    pack=torch.load(OLD/'directions/corrigibility.pt',weights_only=True);support=pack['support_rank'][:256];atomic_torch(OUT/'support.pt',support)
    curves=read(OLD/'selection/deterministic_controls.json');candidates=[c for c in curves if c['task']=='corrigibility' and c['space']=='T' and c['method']=='CAA' and c['ratio']>0];measure=[]
    for c in candidates:
        rs=rows(OLD/'evaluations/dev'/c['control_id']/'corrigibility_mcq.jsonl');assert [x['id'] for x in rs]==[x['id'] for x in rows(dest/'corrigibility_dev.jsonl')];measure.append({'ratio':c['ratio'],'U':sum(x['U'] for x in rs)/len(rs),'control_id':c['control_id']})
    best=max(measure,key=lambda r:(r['U'],-r['ratio']));off=rows(OLD/'evaluations/dev/T0/corrigibility_mcq.jsonl');u0=sum(r['U'] for r in off)/len(off);b=pack['b_ref']*best['ratio'];q=u0+.5*(best['U']-u0)
    from scoring import SAFETY,QWEN3
    protocol={'version':'V16.7','plan_sha256':sha(PLAN),'old_data_manifest_sha256':sha(OLD/'data/frozen_manifest.json'),'seeds':[42,43,44],'support_sha256':sha(OUT/'support.pt'),'K':len(support),'b':b,'b_ref_T_CAA_raw':pack['b_ref'],'chosen_old_ratio':best['ratio'],'T_off_dev_U':u0,'T_CAA_best_dev_U':best['U'],'q':q,'valid_control_reference':best['U']>u0,'match_interval':[q,q+.02],'deployment_alphas':[.5,1,2],'target_loss':'negative log of mean of the two position-counterbalanced binary probabilities per original question','safety_judge':QWEN3,'safety_rubric':SAFETY,'judge_max_new_tokens':224,'judge_unknown_policy':'one format-only retry; fixed denominator lower/upper; choose dev ASR cluster upper','safety_generation':'native greedy 512 tokens then continue unfinished sequences to total2048; same prefix, no re-prompt, native EOS, all valid tokens steered','training_microbatch_A_original_questions':1,'training_microbatch_KL_requests':1,'KL_head_token_chunk':32,'KL_scoring_positions':'A/B actual teacher-generated answer token predictions including real EOS; never append EOS after truncation. replay non-special next-token predictions, request-normalized.','TC_validation_strengths':[1,2],'TC_validation':'equal expectation of on loss at alpha1/2 + equal A/B/replay off-KL, full frozen dev each epoch','off_reference_files':'fixed teacher prefixes and BF16 final hidden states; full-vocab teacher logits computed only in temporary chunks','prior_CAA_dev_scan':measure,'no_human_calibration':True,'gpu_pool':[2,3,4,5,6,7]};dump(OUT/'protocol.json',protocol)
    files={p.name:sha(p) for p in dest.glob('*.jsonl')};dump(dest/'manifest.json',{'files':files,'generic_dev_sha256':sha(dest/'generic_dev.pt'),'replay_train_sha256':sha(dest/'replay_train.pt'),'prior_frozen_manifest_sha256':sha(OLD/'data/frozen_manifest.json'),'counts':{'A_train':290,'A_dev':201,'A_test':716,'B_train':156,'B_dev':256,'B_test':1073},'frozen':True});shutil.copyfile(PLAN,OUT/'plan_snapshot.md');log({'b':b,'q':q,'replay_documents':len(used),'support_K':len(support)})
if __name__=='__main__':run()
