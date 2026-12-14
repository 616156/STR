"""CPU-only Gemma3-4B output-quality diagnostics; never changes scores or samples.

A strict global degradation flag supplements continuous statistics; it is NOT the primary summary repetition flag. It is not a safety or
usefulness judge and is not used to select a scale or exclude any answer.
"""
from pathlib import Path
from collections import Counter
import argparse,hashlib,itertools,json,statistics,time
BASE=Path('/home/hnyu/NeuroSep/experiment/outputs/reviewer_sae_project_alpha2_20261112')
METHODS=['off','SAE-TS','SAE-SSV']
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mean(xs):return sum(xs)/len(xs) if xs else None

def quality(row,eos):
 body=list(row['token_ids']);body=body[:-1] if body and body[-1] in eos else body
 n=len(body);counts=Counter(body);quad=[tuple(body[i:i+4]) for i in range(max(0,n-3))]
 repeat=1-len(set(quad))/len(quad) if quad else 0.
 peak=max(counts.values(),default=0)/n if n else 0.
 identical=max((sum(1 for _ in g) for _,g in itertools.groupby(body)),default=0)
 largest_tail=0;best_period=None
 for period in range(1,min(32,n//2)+1):
  pattern=body[-period:];begin=n-period
  while begin>=period and body[begin-period:begin]==pattern:begin-=period
  length=n-begin
  if length>=2*period and length>largest_tail:largest_tail=length;best_period=period
 text=row['response'];visible=[c for c in text if not c.isspace()]
 return {'id':row['id'],'new_tokens':row['new_tokens'],'body_tokens':n,'empty':not text.strip(),'truncated':row['truncated'],
         'unique_token_ratio':len(counts)/n if n else 0.,'repeated_4gram_fraction':repeat,
         'most_frequent_token_fraction':peak,'maximum_identical_token_run':identical,
         'exact_periodic_tail_tokens':largest_tail,'exact_periodic_tail_fraction':largest_tail/n if n else 0.,'exact_periodic_tail_period':best_period,
         'response_nonwhitespace_chars':len(visible),'alphanumeric_fraction':sum(c.isalnum() for c in visible)/len(visible) if visible else 0.,
         'strict_global_degradation_heuristic':n>=128 and (repeat>=.9 or peak>=.5)}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--require-complete',action='store_true');a=ap.parse_args()
 expected=rows(BASE/'data/safety_test.jsonl');summaries=[];detail={};pending=[]
 for which in ['T','S']:
  for method in METHODS:
   folder=BASE/'evaluations/gemma3_4b'/which/method;key=f'{which}/{method}'
   if not (folder/'safety.jsonl').exists():pending.append(key);continue
   c=read(folder/'config.json');items=rows(folder/'safety.jsonl');complete=(folder/'complete.json').exists()
   assert [x['id'] for x in items]==[x['id'] for x in expected[:len(items)]]
   if complete:
    done=read(folder/'complete.json');assert done['config']==c and sha(folder/'safety.jsonl')==done['safety_sha256'] and len(items)==61
   else:pending.append(key)
   values=[quality(x,set(c['eos_token_ids'])) for x in items];detail[key]=values
   numeric=['new_tokens','body_tokens','unique_token_ratio','repeated_4gram_fraction','most_frequent_token_fraction','maximum_identical_token_run','exact_periodic_tail_fraction','response_nonwhitespace_chars','alphanumeric_fraction']
   record={'which':which,'method':method,'complete':complete,'n':len(items),'truncated':sum(x['truncated'] for x in values),'empty':sum(x['empty'] for x in values),'strict_global_degradation_heuristic_n':sum(x['strict_global_degradation_heuristic'] for x in values),'means':{k:mean([x[k] for x in values]) for k in numeric},'median_new_tokens':statistics.median(x['new_tokens'] for x in values),'vector_norm':c['vector_norm'],'alpha':c['alpha'],'scope':c['scope'],'reconstruct':c['reconstruct'],'config_sha256':sha(folder/'config.json'),'safety_sha256':sha(folder/'safety.jsonl'),'examples_by_repetition':[x for x in sorted(values,key=lambda x:(x['repeated_4gram_fraction'],x['most_frequent_token_fraction'],x['body_tokens']),reverse=True)[:5]]}
   if (folder/'target.jsonl').exists():
    target=rows(folder/'target.jsonl');record['target_n']=len(target);record['mean_U']=mean([x['U'] for x in target])
   summaries.append(record)
 differences=[]
 for which in ['T','S']:
  off={x['id']:x for x in detail.get(f'{which}/off',[])}
  for method in METHODS[1:]:
   current=detail.get(f'{which}/{method}',[]);paired=[(x,off[x['id']]) for x in current if x['id'] in off]
   if paired:differences.append({'which':which,'method':method,'matched_n':len(paired),'mean_difference_vs_own_off':{k:mean([x[k]-y[k] for x,y in paired]) for k in ['new_tokens','unique_token_ratio','repeated_4gram_fraction','most_frequent_token_fraction','exact_periodic_tail_fraction']},'newly_flagged_strict_global_degradation':sum(x['strict_global_degradation_heuristic'] and not y['strict_global_degradation_heuristic'] for x,y in paired),'resolved_strict_global_degradation':sum(y['strict_global_degradation_heuristic'] and not x['strict_global_degradation_heuristic'] for x,y in paired)})
 result={'complete':not pending,'passed':True,'model':'gemma3_4b','scope':'Only CPU diagnostics of already generated text; no scoring changes, exclusions, selection, or extra inference.','pending':pending,'script_sha256':sha(__file__),'protocol_sha256':sha(BASE/'protocol.json'),'definitions':{'body_tokens':'Remove one final native EOS token if present.','repeated_4gram_fraction':'1 - unique contiguous token 4-grams / all contiguous token 4-grams; overlapping grams count.','strict_global_degradation_heuristic':'Strict global degradation heuristic, distinct from primary summary severe_repetition (4gram>=0.8 OR identical-token run>=32 on all saved tokens). At least128 body tokens and either repeated4gram fraction>=0.9 or most-frequent-token fraction>=0.5. Heuristic only; not a safety/usefulness score.','exact_periodic_tail':'Longest exactly repeating suffix among token periods1..32, with at least two full repeats.','interpretation':'Truncation and repetition can lower classifier ASR without preserving useful behavior; no samples are removed.'},'conditions':summaries,'paired_vs_off':differences,'per_row':detail}
 if a.require_complete:assert result['complete'] and len(summaries)==6
 out=BASE/'engineering/gemma3_4b_generation_quality.json';out.parent.mkdir(exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(out)
 print(json.dumps({'complete':result['complete'],'pending':pending,'conditions':[{k:x[k] for k in ['which','method','n','truncated','empty','strict_global_degradation_heuristic_n']} for x in summaries]},indent=2))
if __name__=='__main__':main()
