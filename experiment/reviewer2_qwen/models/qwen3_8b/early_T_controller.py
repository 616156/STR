from run_experiment import *
assert read(OUT/'phase.json')['phase']=='STR_training'
run_jobs([job('fit_T_SSV_42','controls.py','fit','--which','T','--seed',42,'--method','SSV',expected=[OUT/'controls'/vector_name('T',42,'SSV')/'complete.json'])],[3])
dump(OUT/'early_T_controller_complete.json',{'job':'fit_T_SSV_42','time':time.time()})
