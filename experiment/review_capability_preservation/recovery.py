"""Recover interrupted append writes only at frozen inference batch boundaries."""
from cap_common import *

def resume_records(path,order,batch_ends):
 path=Path(path)
 if not path.exists():return []
 records=[];line_ends=[];invalid=None;offset=0
 with path.open('rb') as f:
  while raw:=f.readline():
   offset+=len(raw)
   try:r=json.loads(raw)
   except (json.JSONDecodeError,UnicodeDecodeError):
    # An incomplete final physical line is recoverable; middle corruption is not.
    if f.read(1):raise ValueError(f'Non-final JSON corruption in {path}')
    invalid={'offset':offset-len(raw),'bytes':len(raw)};break
   records.append(r);line_ends.append(offset)
 if [r['index'] for r in records]!=order[:len(records)]:raise ValueError(f'Non-prefix recorded indices in {path}')
 allowed={0,*batch_ends};keep=max(n for n in allowed if n<=len(records))
 if keep==len(records) and invalid is None:return records
 safe_offset=line_ends[keep-1] if keep else 0
 original=path.read_bytes();tail=original[safe_offset:]
 dest=path.parent/'resume_recovery'/f'{time.time_ns()}_{os.getpid()}';dest.mkdir(parents=True,exist_ok=True)
 (dest/'discarded_partial_batch.bin').write_bytes(tail)
 dump(dest/'recovery.json',{'reason':'interrupted final append; recompute whole frozen batch to preserve batch-dependent inference','original_sha256':hashlib.sha256(original).hexdigest(),'archived_tail_sha256':hashlib.sha256(tail).hexdigest(),'original_complete_lines':len(records),'retained_complete_lines':keep,'invalid_final_line':invalid,'time':time.time()})
 temp=path.with_name(path.name+f'.{os.getpid()}.recover');temp.write_bytes(original[:safe_offset]);temp.replace(path)
 log({'recovered':str(path),'retained':keep,'recomputed_valid_rows':len(records)-keep,'invalid_final_line':invalid})
 return records[:keep]
