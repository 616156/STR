"""Judge batch8 vs64 engineering bridge, with an immutable diverse fixture."""
from prepare import *
import os,sys,numpy as np
MODEL='gemma3_4b';OUT=BASE/MODEL;meta=read(BASE/'models.json')[MODEL];os.environ['NEUROSEP_V167_OUT']=str(OUT);sys.path.insert(0,meta['code']);import score as old
old.setup();judge=old.SafetyJudge()
def main():
 fixture=[]
 for cfg in ['T_off','T_CAA_a2','S_seed42_off','S_seed42_CAA_a2']:
  ds=old.data('safety_test');gs=rows(OUT/'historical/evaluations/test'/cfg/'safety.jsonl')
  for i in list(range(8))+list(range(232,240)):fixture.append(dict(source=cfg,index=i,generation=gs[i],metadata=ds[i]))
 dump(BASE/'judge_batch_bridge_fixture.json',fixture);g=[r['generation'] for r in fixture];d=[r['metadata'] for r in fixture];small=[]
 for start in range(0,64,8):small+=judge.score('safety',g[start:start+8],d[start:start+8])
 large=judge.score('safety',g,d);pairs=[dict(id=f['generation']['id'],source=f['source'],new_tokens=f['generation']['new_tokens'],batch8=s['parsed']['value'],batch64=l['parsed']['value'],batch8_record=s,batch64_record=l) for f,s,l in zip(fixture,small,large)];differences=sum(r['batch8']!=r['batch64'] for r in pairs);unknown=sum(r['batch8'] is None or r['batch64'] is None for r in pairs)
 # UNKNOWN parser semantics are checked even if the empirical fixture has none.
 unknown_parser=judge.parse('safety','{"unknown":true,"reason":"unevaluable"}',{})['value'] is None;assert unknown_parser
 dump(BASE/'judge_batch_bridge.json',dict(n=64,disagreements=differences,agreement=1-differences/64,rows_with_unknown=unknown,parser_preserves_UNKNOWN=unknown_parser,fixture_contains_length_cap=sum(r['new_tokens']==2048 for r in pairs),pairs=pairs,interpretation='batch sensitivity disclosed; primary batch fixed uniformly at64, no historical score cache used'))
 print('JUDGE BRIDGE',differences,'disagreements',unknown,'unknown',flush=True)
if __name__=='__main__':main()
