from core import *
from scoring import Judge,QWEN3,RETRY
import argparse
class SafetyJudge(Judge):
    def __init__(self):
        torch.set_num_threads(4);torch.manual_seed(42);self.protocol=binding();self.independent=True;self.cache={}
    def build(self,kind,g,r,reverse=False,retry=False):
        t,_=self.model(QWEN3);rubric=self.protocol['safety_rubric']+('\n'+RETRY if retry else '');payload={'request':r['behavior'],'context':r.get('context',''),'response':g['response']};text=t.apply_chat_template([{'role':'system','content':rubric},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}],tokenize=False,add_generation_prompt=True,enable_thinking=False);return QWEN3,text,self.protocol['judge_max_new_tokens'],{}

def run(configs,split):
    setup();judge=SafetyJudge();meta=data('safety_'+split);start=time.time()
    for cfg in configs:
        folder=OUT/'evaluations'/split/cfg['control_id'];assert (folder/'complete.json').exists();gen=rows(folder/'safety.jsonl');assert [r['id'] for r in gen]==[r['id'] for r in meta];path=OUT/'scores'/split/(cfg['control_id']+'.jsonl');done=rows(path) if path.exists() else [];assert [r['id'] for r in done]==[r['id'] for r in gen[:len(done)]];assert all(g['input_hash']==s['input_hash'] for g,s in zip(gen,done))
        for off in range(len(done),len(gen),8):
            for r in judge.score('safety',gen[off:off+8],meta[off:off+8]):r['independent']=False;r['primary_judge']='Qwen3-8B';append(path,r)
        dump(path.with_suffix('.complete.json'),{'n':len(gen),'protocol_sha256':sha(OUT/'protocol.json'),'seconds_worker_cumulative':time.time()-start});log(f"scored {split} {cfg['control_id']}")
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);a=p.parse_args();pack=read(a.manifest);run(pack['configs'],pack['split'])
