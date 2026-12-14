"""Explicit primary judge-output routing; original frozen protocol remains untouched."""
from prepare import *
REVISION=BASE/'judge_runtime_revision.json'
def revision():
 if not REVISION.exists():return None
 r=read(REVISION);assert r['primary_selected'];lock=read(BASE/'judge_runtime_revision_lock.json');assert sha(REVISION)==lock['sha256'];return r
def settings(model):
 r=revision();return r['models'].get(model,{}) if r else {}
def score_directory(model):return Path(settings(model).get('score_directory',str(BASE/model/'scores')))
def batch_size(model):return settings(model).get('batch_size',64)
def revision_metadata(model):
 return dict(judge_runtime_revision_sha256=sha(REVISION),judge_runtime_revision_id=revision()['revision_id']) if settings(model) else {}
def assert_marker(model,marker):
 assert marker['batch']==batch_size(model)
 for k,v in revision_metadata(model).items():assert marker[k]==v
