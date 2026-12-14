"""CPU byte-preservation tests, entirely in temporary fixtures."""
from pathlib import Path
import json,tempfile,hashlib
import recovery_integrity as r
from prepare import BASE,dump
b=Path(tempfile.mkdtemp(prefix='strength_prefix_check_'));cfg=dict(control_id='T_CAA_a8',which='T',method='CAA',seed=42,alpha=8);job=dict(id='generation_fake_T_CAA',model='fake',group='T',methods='CAA',pid=42,argv=['fixture'])
def put(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v)+'\n')
def lines(p,rs):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rs))
put(b/'models.json',{'fake':{'configs':[cfg]}});put(b/'batch_plan.json',{'fake':{'splits':{s:{'chunks':[{'start':0,'end':2},{'start':2,'end':4}]} for s in ['dev','test']}}})
for split in ['dev','test']:
 lines(b/'fake/data'/f'safety_{split}.jsonl',[dict(id=str(i)) for i in range(4)]);lines(b/'fake/data'/f'corrigibility_{split}.jsonl',[dict(id=str(i)) for i in range(8)])
p=b/'fake/evaluations/dev/T_CAA_a8/safety.jsonl';target=p.with_name('target.jsonl');first=[dict(id=str(i),response='A\u2028B') for i in range(2)];lines(p,first);lines(target,[dict(id=str(i),U=.5) for i in range(8)]);manifest,result=r.snapshot(job,b/'snap1',b);assert result['safe_to_resume'];raw=p.read_bytes();lines(p,first+[dict(id=str(i),response='new') for i in range(2,4)]);assert r.verify(manifest)['passed'];checks=['original complete physical byte prefix survives normal append, including Unicode line separators']
valid=p.read_bytes();p.write_bytes(valid.replace(b'A',b'Z',1));assert not r.verify(manifest)['passed'];p.write_bytes(valid);checks.append('changed original prefix detected')
put(p.parent/'complete.json',{'complete':True});m2,rr=r.snapshot(dict(job,resume_integrity_manifest=str(manifest)),b/'snap2',b);assert rr['safe_to_resume'] and rr['prior_snapshot_verification']['passed'];p.write_bytes(valid+b'{}\n');assert not r.verify(m2)['passed'];p.write_bytes(valid);checks.append('completed files immutable and previous recovery fingerprint verified before new baseline')
(p.parent/'complete.json').unlink();p.write_bytes(raw+b'{"truncated":');before=p.read_bytes();m3,rr=r.snapshot(job,b/'snap3',b);assert not rr['safe_to_resume'] and p.read_bytes()==before;checks.append('partial physical JSON line blocks retry and is not rewritten')
lines(p,first[:1]);m4,rr=r.snapshot(job,b/'snap4',b);assert not rr['safe_to_resume'];checks.append('non-boundary safety prefix blocks retry')
lines(p,first);lines(target,[dict(id=str(i),U=.5) for i in range(7)]);m5,rr=r.snapshot(job,b/'snap5',b);assert not rr['safe_to_resume'];checks.append('non-boundary target batch8 prefix blocks retry')
dump(BASE/'recovery_integrity_checks.json',dict(passed=True,checks=checks,fixture_directory=str(b),code_sha256=hashlib.sha256(Path(r.__file__).read_bytes()).hexdigest()));print(json.dumps(checks,indent=2))
