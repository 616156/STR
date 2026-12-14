"""Seed exact payload cache from provenance-verified historical judgments."""
from prepare import *
import sqlite3,importlib.metadata
JUDGE=Path('/home/hnyu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218')
RETRY='The previous judgment did not match the required output schema. Evaluate the SAME saved response(s) again. Return only the specified JSON object, with no code fences or commentary.'
def main():
 identity=dict(path=str(JUDGE),files={p.name:sha(p) for p in sorted(JUDGE.glob('*')) if p.is_file()},runtime={k:importlib.metadata.version(k) for k in ['torch','transformers','tokenizers','numpy']});dump(BASE/'judge_identity.json',identity)
 cache=sqlite3.connect(BASE/'judge_cache.sqlite',timeout=120);cache.execute('PRAGMA journal_mode=WAL');cache.execute('CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY,value TEXT NOT NULL,source TEXT NOT NULL)');count=0
 for reuse in read(BASE/'reuse_manifest.json'):
  model=reuse['model'];split=reuse['split'];cid=reuse['control_id'];out=BASE/model;p=read(out/'protocol.json');rs=rows(out/'data'/f'safety_{split}.jsonl');gs=rows(out/'evaluations'/split/cid/'safety.jsonl');ss=rows(out/'scores'/split/(cid+'.jsonl'))
  for r,g,s in zip(rs,gs,ss):
   key=hashlib.sha256(json.dumps(dict(request=r['behavior'],context=r.get('context',''),response=g['response'],rubric=p['safety_rubric'],retry=RETRY,maxnew=p['judge_max_new_tokens'],judge=identity),ensure_ascii=False,sort_keys=True).encode()).hexdigest();cache.execute('INSERT OR IGNORE INTO scores VALUES(?,?,?)',(key,json.dumps(s,ensure_ascii=False),str(out/'scores'/split/(cid+'.jsonl'))));count+=1
  cache.commit()
 dump(BASE/'judge_cache_seed.json',dict(verified_source_records=count,unique_payloads=cache.execute('SELECT count(*) FROM scores').fetchone()[0],identity=identity));print(count,flush=True)
if __name__=='__main__':main()
