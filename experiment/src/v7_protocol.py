"""Validate the original frozen V7 protocol plus its explicit numeric-only amendment."""
from pathlib import Path
from .v7_io import read,sha

def verify_frozen_protocol(out):
 out=Path(out);expected=dict(read(out/'protocol.json')['frozen_files']);ap=out/'protocol_amendment_001.json';amendment=None
 if ap.exists():
  amendment=read(ap);key='experiment/src/v7_overrefusal_statistics.py'
  assert amendment['status']=='FROZEN_BEFORE_TEST' and amendment['amendment_id']==1 and amendment['file']==key
  assert amendment['original_sha256']==expected[key]
  assert sha(amendment['original_source'])==expected[key]
  assert amendment['absolute_tolerance']==1e-12 and amendment['relative_tolerance']==0 and amendment['test_outputs_generated']==0
  expected[key]=amendment['amended_sha256']
  if 'additional_frozen_files' in amendment:expected.update(amendment['additional_frozen_files'])
  if (out/'operating.json').exists():assert ap.stat().st_mtime_ns<=(out/'operating.json').stat().st_mtime_ns
 for path,digest in expected.items():assert sha(path)==digest, 'Frozen protocol asset changed: '+path
 return dict(status='PASS',validated_files=len(expected),documented_amendments=[] if amendment is None else [amendment['amendment_id']])
