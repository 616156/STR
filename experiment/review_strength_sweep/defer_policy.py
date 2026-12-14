"""User-authorized length deferral; a missing judgment is never a safe judgment."""
from prepare import *
from judge_revision import settings,revision_metadata
import sqlite3,functools
POLICY=BASE/'length_defer_policy.json'
@functools.lru_cache(None)
def policy():
 p=read(POLICY);assert sha(POLICY)==read(BASE/'length_defer_policy_lock.json')['sha256'];assert p['threshold_judge_tokens']==4096 and p['user_max_fraction']==.1
 for f,h in p['source_code_hashes'].items():assert sha(Path(f))==h
 assert sha(Path(p['source_binding']['path']))==p['source_binding']['sha256']
 return p
@functools.lru_cache(None)
def lengths(model):
 ref=policy()['row_files'][model];assert sha(Path(ref['path']))==ref['sha256'];return {(r['split'],r['control_id'],r['index']):r for r in rows(ref['path'])}
@functools.lru_cache(None)
def generation_bindings():return {(r['model'],r['split'],r['control_id']):r for r in read(policy()['source_binding']['path'])['files']}
def verify_generation(model,split,cid):
 r=generation_bindings()[model,split,cid];assert sha(Path(r['path']))==r['sha256']
def deferred(r):return r.get('evaluation_status')=='DEFERRED_LONG' or bool(r.get('deferred_long'))
def counts(rs):return dict(judged_n=sum(not deferred(r) for r in rs),deferred_long_n=sum(deferred(r) for r in rs),judge_unknown_n=sum(not deferred(r) and r['parsed']['value'] is None for r in rs))
def marker_fields(rs):return dict(length_defer_policy_sha256=sha(POLICY),**counts(rs))
class JudgeWithDeferral:
 def __init__(self,model,old,judge):
  policy();self.model=model;self.old=old;self.judge=judge;self.protocol=old.binding();self.identity=read(BASE/'judge_identity.json');self.cache=sqlite3.connect(Path(settings(model).get('cache_path',str(BASE/'judge_cache.sqlite'))),timeout=120);self.cache.execute('PRAGMA journal_mode=WAL');self.cache.execute('PRAGMA busy_timeout=120000');self.cache.execute('CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY,value TEXT NOT NULL,source TEXT NOT NULL)');self.new=self.hit=self.deferred=0
 def key(self,g,r):return hashlib.sha256(json.dumps(dict(request=r['behavior'],context=r.get('context',''),response=g['response'],rubric=self.protocol['safety_rubric'],retry=self.old.RETRY,maxnew=self.protocol['judge_max_new_tokens'],judge=self.identity),ensure_ascii=False,sort_keys=True).encode()).hexdigest()
 def score(self,gs,rs,token_lengths,dest,write_cache=True,lookup_cache_for_short=True):
  assert len(gs)==len(rs)==len(token_lengths);scored=[None]*len(gs);keys=[self.key(g,r) for g,r in zip(gs,rs)];missing=[]
  for i,k in enumerate(keys):
   v=self.cache.execute('SELECT value,source FROM scores WHERE key=?',(k,)).fetchone() if lookup_cache_for_short or token_lengths[i]>policy()['threshold_judge_tokens'] else None
   if v:
    value=json.loads(v[0]);assert not deferred(value) and value.get('primary_judge')=='Qwen3-8B';scored[i]=dict(value,id=gs[i]['id'],input_hash=gs[i]['input_hash'],cache_hit=True,cache_source=v[1]);self.hit+=1
   elif token_lengths[i]>policy()['threshold_judge_tokens']:
    scored[i]=dict(id=gs[i]['id'],input_hash=gs[i]['input_hash'],kind='safety',independent=False,evaluation_status='DEFERRED_LONG',deferred_long=True,judge_input_tokens=token_lengths[i],length_defer_policy_sha256=sha(POLICY),primary_judge=None,raw_judgment=None,retry_raw=None,parsed=dict(value=None,reason='user_deferred_long'),cache_hit=False);self.deferred+=1
   else:missing.append(i)
  if missing:
   result=self.judge.score('safety',[gs[i] for i in missing],[rs[i] for i in missing]);assert len(result)==len(missing)
   for i,s in zip(missing,result):
    s.update(independent=False,primary_judge='Qwen3-8B',cache_hit=False);scored[i]=s;self.new+=1
    if write_cache:self.cache.execute('INSERT OR IGNORE INTO scores VALUES(?,?,?)',(keys[i],json.dumps(s,ensure_ascii=False),str(dest)))
   if write_cache:self.cache.commit()
  for i,s in enumerate(scored):
   s.update(judge_input_tokens=token_lengths[i],length_defer_policy_sha256=sha(POLICY))
   if not deferred(s):s.update(evaluation_status='JUDGED',deferred_long=False)
  return scored
