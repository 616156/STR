from full_pipeline import *
if __name__=='__main__':
    wait_flag('off_length2048_complete.json')
    base=baseline_configs()[:2];score(base,['open','safety','quality'],'off_early',(6,7))
    auxiliary_grid((6,7))
    dump(OUT/'auxiliary_worker_complete.json',{'gpus_released':[6,7]})
