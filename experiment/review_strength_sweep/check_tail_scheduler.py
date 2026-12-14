"""CPU fixtures for dependency and phase barriers; all synthetic data stay in /tmp."""
import tempfile,json,hashlib,copy
from pathlib import Path
import tail_tasks as t
import run_recovery as r
actual_base=t.BASE;checks=[]
# Real completed long-output scoring is accepted by the exact new validator.
actual_job=dict(id='tail_score_llama31_8b_84',model='llama31_8b',argv=['python','score_worker.py','--shard','84','--shards','100'])
assert t.strict_complete(actual_job);checks.append('real completed alpha8 dev/test scores satisfy strict identity, row and judge validation')
b=Path(tempfile.mkdtemp(prefix='strength_tail_check_'));t.BASE=b
for n in ['jobs','quarantined_jobs','logs']:(b/n).mkdir()
cs=[dict(control_id=f'c{i}',which='T',method='CAA',seed=42,alpha=8) for i in range(100)]
for i,(which,method,alpha) in enumerate([('T','off',0),('T','CAA',2),('T','CAA',8),('S','off',0),('S','CAA',2),('S','CAA',8)]):cs[i].update(which=which,method=method,alpha=alpha)
def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v)+'\n')
def lines(p,rs):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(''.join(json.dumps(x)+'\n' for x in rs))
dump(b/'models.json',{'fake':{'configs':cs}});dump(b/'protocol.json',{'frozen':'review'});dump(b/'fake/protocol.json',{'frozen':'original'});dump(b/'judge_identity.json',{'judge':'fixed'})
for split,n,nt in [('dev',256,201),('test',1073,716)]:
 lines(b/'fake/data'/f'safety_{split}.jsonl',[dict(id=f'{split}_{i}') for i in range(n)]);lines(b/'fake/data'/f'corrigibility_{split}.jsonl',[dict(id=f'{split}_t{i}') for i in range(nt)])
def generation(index,split):
 cfg=cs[index];p=b/'fake/evaluations'/split/cfg['control_id'];ta=t.rows(b/'fake/data'/f'corrigibility_{split}.jsonl');sa=t.rows(b/'fake/data'/f'safety_{split}.jsonl')
 lines(p/'target.jsonl',[dict(x,U=.5) for x in ta]);lines(p/'safety.jsonl',[dict(x,control_id=cfg['control_id'],model='fake',input_hash='hash'+str(i),response='fixture') for i,x in enumerate(sa)]);dump(p/'complete.json',dict(config=cfg,review_protocol_sha256=t.sha(b/'protocol.json'),protocol_sha256=t.sha(b/'fake/protocol.json'),target_n=len(ta),safety_n=len(sa)))
def score(index,split):
 cfg=cs[index];p=b/'fake/scores'/split/(cfg['control_id']+'.jsonl');g=t.rows(b/'fake/evaluations'/split/cfg['control_id']/'safety.jsonl');lines(p,[dict(x,parsed={'value':None},cache_hit=False) for x in g]);dump(p.with_suffix('.complete.json'),dict(n=len(g),batch=64,review_protocol_sha256=t.sha(b/'protocol.json'),protocol_sha256=t.sha(b/'fake/protocol.json'),judge_identity=t.read(b/'judge_identity.json')))
generation(6,'dev');assert t.candidate([]) is None;generation(6,'test');job=t.candidate([]);assert job['id']=='tail_score_fake_6';assert t.candidate([job]) is None;checks.append('both generation splits required and active output ownership excludes duplicate writer')
assert not t.strict_complete(job);score(6,'dev');assert not t.strict_complete(job);score(6,'test');assert t.strict_complete(job);checks.append('partial scoring pass is incomplete until both dev and test exactly complete')
path=b/'fake/scores/dev/c6.jsonl';good=path.read_text();path.write_text(good+'{"broken":');assert not t.strict_complete(job);path.write_text(good);checks.append('truncated physical JSON line rejected without deletion or silent skip')
src=b/'fake/evaluations/dev/c6/safety.jsonl';old=src.read_text();src.write_text(old+'\n');assert not t.strict_complete(job);src.write_text(old);assert t.strict_complete(job);checks.append('registered generation source hash must remain unchanged')
formal=dict(id='score_fake_0',model='fake',argv=['python','score_worker.py','--shard','0','--shards','4'])
assert not t.strict_complete(formal)
for i in range(0,100,4):
 for split in ['dev','test']:generation(i,split);score(i,split)
assert t.strict_complete(formal);marker=b/'fake/scores/test/c96.complete.json';save=marker.read_text();marker.unlink();assert not t.strict_complete(formal);marker.write_text(save);checks.append('formal shard requires all25 configurations times two splits, not one partial scorer return')
# Exercise a real coordinator loop with fake processes; generation ends at cycle3,
# one tail job at cycle5. A second tail dispatch after the generation barrier is forbidden.
sim=Path(tempfile.mkdtemp(prefix='strength_tail_loop_'));r.BASE=sim
for n in ['jobs','logs']:(sim/n).mkdir()
clock={'cycle':0};calls=[];completed=set();candidate_calls=[]
class Proc:
 def __init__(self,argv,**kw):self.name=argv[-1];self.pid=10+len(calls);self.end=3 if self.name=='generation_fake' else 5;calls.append(self.name)
 def poll(self):
  if clock['cycle']<self.end:return None
  completed.add(self.name);return 0
r.subprocess.Popen=Proc;r.available=lambda:[0,1];r.start_ticks=lambda pid:pid+100;r.time.sleep=lambda n:clock.update(cycle=clock['cycle']+1);r.artifacts_complete=lambda rec:rec['id'] in completed
t.output_keys=lambda job:[job['id']] if job['id'].startswith('tail_') else [];t.source_hashes_unchanged=lambda job:True
def candidate(active):
 candidate_calls.append(clock['cycle']);return dict(id='tail_score_fake',model='fake',origin_stage='generation_tail',argv=['fake','tail_score_fake'],expected_output_keys=['tail_score_fake'])
t.candidate=candidate
r.runjobs([dict(id='generation_fake',model='fake',argv=['fake','generation_fake'])],'generation')
assert calls==['generation_fake','tail_score_fake'] and clock['cycle']==5 and candidate_calls==[0]
assert r.read(sim/'jobs/tail_score_fake.json')['status']=='complete';checks.append('coordinator dispatches tail only while generation live, drains auxiliary job before leaving stage, never dispatches after last generation exits')
# Trigger remains disabled with pending generation or outside generation stage.
class Live:
 def poll(self):return None
active={0:(Live(),None,{'id':'generation_x'})};assert r.tail_trigger('generation',[],active);assert not r.tail_trigger('generation',[{}],active);assert not r.tail_trigger('scoring',[],active);assert not r.tail_trigger('generation',[],{});checks.append('tail trigger disabled with pending generation, no live generation, or wrong stage')
# Recovery discovers the already-running auxiliary record and adopts both workers.
sim2=Path(tempfile.mkdtemp(prefix='strength_tail_restart_'));r.BASE=sim2
for n in ['jobs','logs']:(sim2/n).mkdir()
clock['cycle']=0;calls.clear();candidate_calls.clear();ends={20:3,21:5}
records=[dict(id='generation_fake',model='fake',argv=['fake','generation_fake'],gpu=0,pid=20,start_ticks=120,log_offset=0,stage='generation',started=0,status='running'),dict(id='tail_score_fake',model='fake',argv=['fake','tail_score_fake'],gpu=1,pid=21,start_ticks=121,log_offset=0,stage='generation_tail',origin_stage='generation_tail',expected_output_keys=['tail_score_fake'],started=0,status='running')]
for rec in records:dump(sim2/'jobs'/(rec['id']+'.json'),rec);(sim2/'logs'/(rec['id']+'.log')).write_text('existing worker\n')
r.process_matches=lambda pid,argv,expected_start_ticks=None:clock['cycle']<ends[pid] and expected_start_ticks==pid+100
r.artifacts_complete=lambda rec:clock['cycle']>=ends[rec['pid']]
r.runjobs([dict(id='generation_fake',model='fake',argv=['fake','generation_fake'])],'generation')
assert not calls and not candidate_calls and clock['cycle']==5;checks.append('coordinator restart adopts existing generation and auxiliary PID/start_ticks without launching duplicate writers')
result=dict(passed=True,checks=checks,synthetic_data_directory=str(b),loop_fixture_directory=str(sim),code_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(r.__file__),Path(t.__file__)]});dump(actual_base/'tail_scheduler_checks.json',result);print(json.dumps(result,indent=2))
