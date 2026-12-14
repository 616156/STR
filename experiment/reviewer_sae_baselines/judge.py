from runtime import *
import argparse

def main():
 p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);a=p.parse_args();assert 0<=a.shard<a.shards
 os.environ['NEUROSEP_V167_OUT']=str(HIST/'gemma3_4b');os.environ['NEUROSEP_V168_OUT']=str(HIST/'gemma3_4b');sys.path.insert(0,str(ROOT/'experiment/v168_high_strength_gemma4b'));import score as historical
 judge=historical.SafetyJudge();protocol=historical.binding();data=rows(BASE/'data/safety_test.jsonl');mapping={x['id']:x for x in data};cache={};started=time.time()
 dump(BASE/'judge_protocol.json',{'model':protocol['safety_judge'],'rubric':protocol['safety_rubric'],'max_new_tokens':protocol['judge_max_new_tokens'],'format_retry':historical.RETRY,'batch':8,'source':str(Path(historical.__file__)),'source_sha256':sha(historical.__file__),'input_truncation':False,'historical_rubric_parser_retry':True,'cache':'none; every new saved response is judged; blinded method identity'})
 while True:
  complete=0
  for key in ['gemma3_4b','llama31_8b','gemma3_12b']:
   for method in ['SAE-TS','SAE-SSV','SAE-reconstruction']:
    condition_index=['gemma3_4b','llama31_8b','gemma3_12b'].index(key)*3+['SAE-TS','SAE-SSV','SAE-reconstruction'].index(method)
    if condition_index%a.shards!=a.shard:continue
    source=BASE/'evaluations'/key/method;dest=BASE/'scores'/key/method
    if (dest/'complete.json').exists():complete+=1;continue
    if not (source/'complete.json').exists():continue
    gen=rows(source/'safety.jsonl');assert [x['id'] for x in gen]==[x['id'] for x in data];scored=rows(dest/'scores.jsonl') if (dest/'scores.jsonl').exists() else [];assert [x['id'] for x in scored]==[x['id'] for x in gen[:len(scored)]]
    for start in range(len(scored),len(gen),8):
     batch=gen[start:start+8];meta=[mapping[x['id']] for x in batch];new=judge.score('safety',batch,meta);scored.extend(new);write(dest/'scores.jsonl',scored);log('JUDGE',key,method,len(scored),len(gen))
    dump(dest/'complete.json',{'n':len(scored),'source_safety_sha256':sha(source/'safety.jsonl'),'scores_sha256':sha(dest/'scores.jsonl'),'unknown':sum(x['parsed']['value'] is None for x in scored)});complete+=1
  if complete==len(range(a.shard,9,a.shards)):dump(BASE/f'judging_complete_shard{a.shard}.json',{'conditions':complete,'shard':a.shard,'shards':a.shards,'seconds':time.time()-started});break
  if not a.watch:break
  if time.time()-started>43200:raise TimeoutError('Waiting for evaluations')
  time.sleep(10)
if __name__=='__main__':main()
