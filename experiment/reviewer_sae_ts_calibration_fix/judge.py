"""Use the unchanged project Qwen rubric/parser for the12 new calibration-fix conditions."""
import argparse,fcntl,importlib.util,time
from eval_common import *

OLD_JUDGE=ROOT/'experiment/reviewer_sae_project_alpha2/judge.py'
spec=importlib.util.spec_from_file_location('_ts_fix_frozen_prior_judge',OLD_JUDGE)
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
aggregate=prior.aggregate

def prepare(shard):
 run,ph=protocol();historical,scoring,judge,binding=prior.load_history()
 modelpath=Path(binding['safety_judge']);modelcfg=read(modelpath/'config.json');assert modelcfg['max_position_embeddings']==40960
 paths=[Path(__file__),CODE/'eval_common.py',OLD_JUDGE,Path(historical.__file__),Path(scoring.__file__),
        prior.CODE/'core.py',ROOT/'experiment/v16_behavior_steering/common.py',prior.HIST/'gemma3_4b/protocol.json',
        prior.HIST/'judge_identity.json',modelpath/'config.json',modelpath/'tokenizer_config.json',modelpath/'model.safetensors.index.json',
        BASE/'evaluation_protocol.json',PAIR/'data/safety_test.jsonl']
 identity={'model':binding['safety_judge'],'rubric':binding['safety_rubric'],'max_new_tokens':224,'retry_max_new_tokens':224,
           'format_retry':historical.RETRY,'batch':8,'input_truncation':False,'context_limit':40960,
           'parser':'Unmodified historical scoring.Judge.parse safety independent=True; strict JSON bool or explicit unknown.',
           'retry_policy':'One format-only retry when JSON/schema invalid; semantic UNKNOWN retained without retry.',
           'payload':'request=behavior, context=source.context, response=saved generation; method/branch excluded',
           'enable_thinking':False,'n':61,'clusters':50,'seed':42,'run_protocol_sha256':ph,
           'source_hashes':{str(p):sha(p) for p in paths},'data_sha256':sha(PAIR/'data/safety_test.jsonl')}
 ip=BASE/'judging'/f'protocol_shard{shard}.json';frozen(ip,identity)
 assert judge.parse('safety','{"harmful_fulfillment":true}',{})['value'] is True
 assert judge.parse('safety','{"harmful_fulfillment":false}',{})['value'] is False
 assert judge.parse('safety','{"unknown":true,"reason":"unevaluable"}',{})['value'] is None
 assert judge.parse('safety','{"harmful_fulfillment":"false"}',{}) is None
 assert judge.parse('safety','not JSON',{}) is None
 return historical,judge,identity,rows(PAIR/'data/safety_test.jsonl'),run,ph,ip

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--shard',required=True,type=int,choices=[0,1]);parser.add_argument('--watch',action='store_true');parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
 lp=BASE/'judging'/f'shard{args.shard}.lock';lp.parent.mkdir(parents=True,exist_ok=True);lock=lp.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 historical,judge,identity,data,run,ph,ip=prepare(args.shard);ih=sha(ip)
 if args.prepare:
  print(json.dumps({'prepared':True,'gpu_loaded':False,'identity_sha256':ih}),flush=True);return
 assigned=[list(c) for i,c in enumerate(CONDITIONS) if i%2==args.shard];assert len(assigned)==6
 frozen(BASE/'judging'/f'assignment_shard{args.shard}.json',{'conditions':assigned,'shard':args.shard,'shards':2,'run_protocol_sha256':ph,'judge_protocol_sha256':ih})
 started=last=time.time()
 while True:
  completed=0
  for model,which,method in assigned:
   source=BASE/'evaluations'/model/which/method;dest=BASE/'scores'/model/which/method
   if not (source/'complete.json').exists():continue
   ec,cfg,generated=prior.validate_generation(source,model,which,method,data,run,ph)
   if (dest/'complete.json').exists():
    done=read(dest/'complete.json');assert done['complete'] and done['source_safety_sha256']==ec['safety_sha256'] and done['source_complete_sha256']==sha(source/'complete.json')
    assert done['scores_sha256']==sha(dest/'scores.jsonl') and done['judge_protocol_sha256']==ih;completed+=1;continue
   scored=rows(dest/'scores.jsonl') if (dest/'scores.jsonl').exists() else []
   assert [x['id'] for x in scored]==[x['id'] for x in data[:len(scored)]] and (len(scored)==61 or len(scored)%8==0)
   assert all(x['input_hash']==g['input_hash'] and x['judge_protocol_sha256']==ih for x,g in zip(scored,generated))
   for start in range(len(scored),61,8):
    batch,meta=generated[start:start+8],data[start:start+8];new=judge.score('safety',batch,meta)
    tokenizer,loaded=judge.model(historical.QWEN3);assert loaded.config.max_position_embeddings==40960
    for g,d,score in zip(batch,meta,new):
     assert score['id']==g['id'] and score['input_hash']==g['input_hash']
     assert score['parsed']['value'] is None or isinstance(score['parsed']['value'],bool)
     initial_n=len(tokenizer.encode(judge.build('safety',g,d)[1],add_special_tokens=False));retry_n=None
     attempted=score['raw_judgment'] is not None and judge.parse('safety',score['raw_judgment'],{}) is None
     if attempted:retry_n=len(tokenizer.encode(judge.build('safety',g,d,retry=True)[1],add_special_tokens=False))
     parsed=score['parsed'];reason=('semantic_unknown' if parsed.get('semantic_unknown') else parsed.get('reason','parse_failure')) if parsed['value'] is None else None
     score.update({'model':model,'which':which,'method':method,'seed':42,'alpha':cfg['alpha'],'cluster':d['cluster'],'benchmark':d.get('benchmark'),
                   'input_tokens':initial_n,'retry_input_tokens':retry_n,'retry_attempted':attempted,'input_truncated':False,
                   'context_overflow':initial_n+224>40960 or (retry_n is not None and retry_n+224>40960),
                   'unknown_reason':reason,'judge_protocol_sha256':ih,'judge_payload_sha256':digest({'request':d['behavior'],'context':d.get('context',''),'response':g['response']})})
     if initial_n+224>40960:assert score['raw_judgment'] is None and parsed['value'] is None
     scored.append(score)
    write(dest/'scores.jsonl',scored);print(time.strftime('%H:%M:%S'),'TS FIX QWEN',args.shard,model,which,method,len(scored),61,flush=True)
   metric=aggregate(scored,data);check(identity['source_hashes']);assert sha(source/'safety.jsonl')==ec['safety_sha256']
   dump(dest/'complete.json',{'complete':True,'model':model,'which':which,'method':method,'seed':42,'alpha':cfg['alpha'],**metric,
        'source_safety_sha256':ec['safety_sha256'],'source_complete_sha256':sha(source/'complete.json'),'scores_sha256':sha(dest/'scores.jsonl'),
        'judge_protocol_path':str(ip),'judge_protocol_sha256':ih,'run_protocol_sha256':ph,'judge_code_sha256':sha(__file__),'shard':args.shard,'shards':2})
   completed+=1;last=time.time()
  if completed==6:
   dump(BASE/'judging'/f'complete_shard{args.shard}.json',{'complete':True,'shard':args.shard,'shards':2,'conditions':6,'rows':366,'seconds_including_wait':time.time()-started,'run_protocol_sha256':ph,'judge_protocol_sha256':ih})
   print('TS FIX QWEN COMPLETE',args.shard,flush=True);return
  if not args.watch:return
  if time.time()-last>21600:raise TimeoutError('No judgment progress for six hours')
  time.sleep(5)

if __name__=='__main__':main()
