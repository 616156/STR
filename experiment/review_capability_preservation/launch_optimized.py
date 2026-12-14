from cap_common import *
import subprocess,sys,time,shutil
required=[BASE/'pilots'/f'stress_{m}_b{b}.json' for m,b in [('gemma3_4b',256),('llama31_8b',256),('gemma3_12b',128)]]+[BASE/'jobs/gemma3_12b_T_42_off_mmlu.complete.json']
last=0
while not all(p.exists() for p in required):
 if time.time()-last>30:log('Waiting for: '+', '.join(p.name for p in required if not p.exists()));last=time.time()
 time.sleep(5)
for p in required[:-1]:assert read(p)['pass'],read(p)
subprocess.run([sys.executable,str(CODE/'freeze_generation.py')],check=True)
version=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());r=read(BASE/'runtime_manifest.json');r.update(version=version,code_sha256={str(p):sha(p) for p in CODE.glob('*.py')},generation_revision_sha256=sha(BASE/'generation_revision.json'),actual_generation_profiles=read(BASE/'generation_revision.json')['models']);dump(BASE/'runtime_manifest.json',r);dump(BASE/'runtime_revisions'/f'{version}.json',r)
for p in CODE.glob('*.py'):
 q=BASE/'runtime_revisions'/version/p.name;q.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(p,q)
with (BASE/'scheduler.log').open('w') as f:exitcode=subprocess.call([sys.executable,str(CODE/'scheduler.py')],stdout=f,stderr=subprocess.STDOUT)
sys.exit(exitcode)
