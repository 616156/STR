import concurrent.futures
from scheduler import stage,CODE,BASE,dump,stamp

def check(layer,gpu):
    stage(layer,gpu,'F_directions',[str(CODE/'controls.py'),'directions','--which','F','--seed','42'])
    stage(layer,gpu,'preflight',[str(CODE/'preflight.py')]+(['--baseline'] if layer==17 else []))
    return layer
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        done=list(pool.map(lambda p:check(*p),[(0,0),(17,1),(33,2)]))
    dump(BASE/'preflight/complete.json',{'complete':True,'layers':done,'time':stamp()})
