from scheduler import *
assert read(OUT/'engineering_checks.json')['backbone_frozen']
for which in ['T','F']:
    from controls import prepare
    prepare(which,42)
jobs=[script_job(f'train_TC_{seed}','train_tc.py','--seed',str(seed)) for seed in [42,43,44]]
for seed in [42,43,44]:
    for which,method in [('T','SSV'),('T','OPIUM'),('F','OPIUM')]:jobs.append(script_job(f'fit_{which}_{method}_{seed}','controls.py','fit','--which',which,'--seed',str(seed),'--method',method))
jobs_run(jobs);dump(OUT/'initial_training_complete.json',{'TC_seeds':[42,43,44],'T_F_controls_complete':True})
