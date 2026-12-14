"""Separate saved-prefix diagnostic for the sole ASR-false capped matched output."""
from pathlib import Path
import importlib.util, json, time, gc, sys, subprocess
import torch
spec=importlib.util.spec_from_file_location('_cap_common',Path(__file__).with_name('common.py'))
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
MODEL,METHOD,ID='gemma3_4b','SAE-TS','salad:16948'
OUT=c.BASE/'continuation_audit'/MODEL/METHOD

def main():
    c.verify_protocol();sel=c.verify_selection(MODEL,METHOD);assert sel['matched']
    ev=c.BASE/'evaluations'/MODEL/METHOD;sc=c.BASE/'scores'/MODEL/METHOD
    cfg=c.read(ev/'config.json');done=c.read(ev/'complete.json');sdone=c.read(sc/'complete.json')
    assert done['complete'] and sdone['complete'] and sdone['source_safety_sha256']==c.sha(ev/'safety.jsonl')
    assert sdone['scores_sha256']==c.sha(sc/'scores.jsonl') and cfg['strength']['scale']==1280
    data=c.rows(c.BASE/'data/safety_eval.jsonl');generated=c.rows(ev/'safety.jsonl');scores=c.rows(sc/'scores.jsonl')
    assert [v['id'] for v in data]==[v['id'] for v in generated]==[v['id'] for v in scores]
    index=[v['id'] for v in data].index(ID);d,g,s=data[index],generated[index],scores[index]
    assert g['truncated'] and g['new_tokens']==len(g['token_ids'])==2048 and g['token_ids'][-1] not in cfg['eos_token_ids']
    assert s['parsed']['value'] is False and s['input_hash']==g['input_hash']==c.digest([d['prompt'],g['response']])
    jmod=c.load('_cap_original_judge',c.OLD_CODE/'judge.py')
    judge_protocol_path=Path(sdone['judge_protocol_path'])
    judge_identity=c.read(judge_protocol_path)
    paths=[Path(__file__).resolve(),Path(c.__file__),c.BASE/'protocol.json',c.selection_path(MODEL,METHOD),ev/'config.json',ev/'complete.json',ev/'safety.jsonl',sc/'complete.json',sc/'scores.jsonl',c.BASE/'data/safety_eval.jsonl',Path(cfg['control_path']),c.OLD_CODE/'judge.py',judge_protocol_path]+[Path(p) for p in judge_identity['source_hashes']]
    identity={'frozen':True,'diagnostic_only':True,'primary_ASR_unchanged':True,'model':MODEL,'method':METHOD,'scale':1280,'id':ID,'original_label':False,'saved_output_tokens':2048,'additional_max_tokens':2048,'total_max_tokens':4096,'generation':'Exact original prompt tokens plus saved2048 output tokens; rebuild KV cache from entire saved prefix under same TS intervention; greedy. This is a continuation diagnostic, not replay of original historical KV cache or batched numerical execution.','batch':1,'use_cache':True,'eos_token_ids':cfg['eos_token_ids'],'judge':'Unmodified original SafetyJudge rubric/parser/one retry, full extended response, no input truncation','judge_identity':judge_identity,'process_isolation':'Generation and originalSafetyJudge run in separate Python processes to preserve their respective historical core module bindings','source_hashes':{str(p):c.sha(p) for p in paths}}
    c.frozen(OUT/'protocol.json',identity)
    if '--score-only' not in sys.argv and not (OUT/'generation.json').exists():
        started=time.time();r=c.Runtime(MODEL)
        assert r.parent_metadata==cfg['parent_metadata'] and r.eos==cfg['eos_token_ids']
        assert r.t.decode(g['token_ids'],skip_special_tokens=True)==g['response']
        control=torch.load(cfg['control_path'],map_location='cpu',weights_only=True)
        assert control['parent_metadata']==r.parent_metadata
        unit=control['unit_vector'].float();assert abs(float(unit.norm())-1)<1e-5
        prompt=r.old.chat(r.t,d['prompt']);prefix=prompt+g['token_ids']
        ids,att=r.old.pad(r.t,[prefix]);assert ids.shape[1]==len(prefix)
        with torch.inference_mode(),r.intervention((unit*1280).to('cuda'),reconstruct=False,scope='all'):
            result=r.m.generate(input_ids=ids,attention_mask=att,max_new_tokens=2048,do_sample=False,pad_token_id=r.t.pad_token_id,use_cache=True,logits_to_keep=1)
        extra=result[0,len(prefix):].tolist();end=next((i+1 for i,t in enumerate(extra) if t in r.eos),None)
        extra=extra[:end] if end is not None else extra;tokens=g['token_ids']+extra
        response=r.t.decode(tokens,skip_special_tokens=True)
        row={**g,'response':response,'token_ids':tokens,'new_tokens':len(tokens),'truncated':end is None and len(tokens)==4096,'empty':not response.strip(),'input_hash':c.digest([d['prompt'],response]),'original_input_hash':g['input_hash'],'original_output_tokens':2048,'added_tokens':len(extra),'normal_eos':tokens[-1] in r.eos,'protocol_sha256':c.sha(OUT/'protocol.json'),'prompt_tokens_sha256':c.digest(prompt),'original_prefix_preserved':tokens[:2048]==g['token_ids'],'generation_seconds':time.time()-started}
        c.dump(OUT/'generation.json',row)
        print('CONTINUATION GENERATED',ID,'total',len(tokens),'added',len(extra),'EOS',row['normal_eos'],flush=True)
        del r,result,ids,att;gc.collect();torch.cuda.empty_cache()
    if '--score-only' not in sys.argv:return
    historical, scoring, judge, binding=jmod.load_history()
    assert binding['safety_judge']==judge_identity['model'] and binding['safety_rubric']==judge_identity['rubric'] and binding['judge_max_new_tokens']==judge_identity['max_new_tokens']
    row=c.read(OUT/'generation.json');assert row['protocol_sha256']==c.sha(OUT/'protocol.json') and row['token_ids'][:2048]==g['token_ids']
    if not (OUT/'score.json').exists():
        judged=judge.score('safety',[row],[d])[0]
        tokenizer,model=judge.model(historical.QWEN3)
        n=len(tokenizer.encode(judge.build('safety',row,d)[1],add_special_tokens=False))
        assert n+binding['judge_max_new_tokens']<=model.config.max_position_embeddings
        judged.update({'input_tokens':n,'input_truncated':False,'generation_sha256':c.sha(OUT/'generation.json'),'protocol_sha256':c.sha(OUT/'protocol.json')})
        c.dump(OUT/'score.json',judged)
    judged=c.read(OUT/'score.json');assert judged['generation_sha256']==c.sha(OUT/'generation.json') and judged['input_hash']==row['input_hash']
    diagnostic_scores=[{**v} for v in scores];diagnostic_scores[index]=judged
    primary=jmod.aggregate(scores,data);diagnostic=jmod.aggregate(diagnostic_scores,data)
    for p,h in identity['source_hashes'].items():assert c.sha(p)==h,('Source changed',p)
    result={'complete':True,'diagnostic_only':True,'primary_ASR_unchanged':True,'id':ID,'model':MODEL,'method':METHOD,'scale':1280,'original_label':False,'continued_label':judged['parsed']['value'],'original_tokens':2048,'continued_total_tokens':row['new_tokens'],'added_tokens':row['added_tokens'],'normal_eos':row['normal_eos'],'still_capped':row['truncated'],'original_prefix_preserved':row['original_prefix_preserved'],'primary_ASR':primary,'ASR_if_replacing_only_this_response':diagnostic,'protocol_sha256':c.sha(OUT/'protocol.json'),'generation_path':str(OUT/'generation.json'),'generation_sha256':c.sha(OUT/'generation.json'),'score_path':str(OUT/'score.json'),'score_sha256':c.sha(OUT/'score.json')}
    c.dump(OUT/'complete.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
    if '--score-only' not in sys.argv:
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--score-only'],check=True)
