from run_experiment import *
assert all((OUT/'tc'/str(s)/'complete.json').exists() for s in [42,43,44])
assert read(OUT/'phase.json')['phase']=='T_controllers'
run_jobs([job('directions_S_42','controls.py','directions','--which','S','--seed',42,expected=[direction_path('S',42)])],[3])
dump(OUT/'early_S_direction_complete.json',{'seed':42,'time':time.time()})
