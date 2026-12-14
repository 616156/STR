"""Single shared run-level integrity check of frozen model/tokenizer assets."""
from cap_common import *
import concurrent.futures

def check(r):
 p=Path(r.get('path',r.get('resolved_path')))
 size=p.stat().st_size;actual=sha(p)
 return {**r,'verified_path':str(p),'actual_size':size,'actual_sha256':actual,'passed':size==r['size'] and actual==r['sha256']}

def main():
 source=OLD/'asset_checks.json';expected=read(source);began=time.time()
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  results=[]
  for r in pool.map(check,expected):
   results.append(r);log({'checked':len(results),'total':len(expected),'path':r['verified_path'],'passed':r['passed']})
 payload={'source_manifest':str(source),'source_manifest_sha256':sha(source),'started_unix':began,'finished_unix':time.time(),'records':len(results),'bytes':sum(r['actual_size'] for r in results),'all_passed':all(r['passed'] for r in results),'checks':results}
 dump(BASE/'backbone_integrity.json',payload)
 assert payload['all_passed'],'Frozen backbone/tokenizer mismatch: stop and investigate'
 log({'all_passed':True,'records':len(results),'seconds':time.time()-began})
if __name__=='__main__':main()
