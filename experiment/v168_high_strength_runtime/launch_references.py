from scheduler import *
gpus=tuple(int(x) for x in os.environ.get('V168_GPUS','2,3,4,5,6').split(','))
jobs_run([script_job(f'ref_{g}_{s}','references.py','--group',g,'--split',s) for g in ['A','B','R'] for s in ['train','dev']],gpus)
