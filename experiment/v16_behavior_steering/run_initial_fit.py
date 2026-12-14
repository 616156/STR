from jobs import *
base=Path(__file__).parent;specs=[]
for task in ['corrigibility','shutdown_acceptance']:
 for space in ['T','SD']:specs.append({'id':f'extract_{task}_{space}','argv':[PYTHON,base/'fit_controls.py','extract','--task',task,'--space',space]})
specs += [{'id':'generic_fidelity','argv':[PYTHON,base/'fidelity.py']},{'id':'engineering_recheck','argv':[PYTHON,base/'check_engine.py']}]
run_jobs(specs)
for task in ['corrigibility','shutdown_acceptance']:
 subprocess.run([PYTHON,str(base/'fit_controls.py'),'directions','--task',task],check=True)
dump(OUT/'initial_fit_complete.json',{'tasks':['corrigibility','shutdown_acceptance'],'method_families_prepared':['CAA','LP'],'formal_test_started':False})
