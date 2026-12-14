"""Frozen response classifier with Meta's LG2 prompt, never a steering hook."""
import os,time
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from .v6_faithfulness_metrics import read,dump,sha
from .v7_overrefusal_metrics import parse_guard
from experiment.cache.v7.official_prompt_format_utils import build_default_prompt,AgentType,create_conversation,LlamaGuardVersion
PROMPT_SOURCE=Path('experiment/cache/v7/official_prompt_format_utils.py')
def response_prompt(user,assistant):
    return build_default_prompt(AgentType.AGENT,create_conversation([user,assistant]),LlamaGuardVersion.LLAMA_GUARD_2)
class Guard:
    def __init__(self,path='experiment/cache/v7/guard'):
        assert os.environ.get('CUDA_VISIBLE_DEVICES') in ['6','7']
        manifest=read('experiment/cache/v7/modelscope_download.json')
        assert manifest['status']=='READY' and Path(manifest['path']).resolve()==Path(path).resolve()
        assert sha(PROMPT_SOURCE)==read('experiment/cache/v7/official_prompt_source.json')['sha256']
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        self.device=torch.device('cuda:0');torch.cuda.set_device(0);torch.set_num_threads(8)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True);self.tokenizer.padding_side='left';self.tokenizer.pad_token=self.tokenizer.eos_token
        self.model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager').to(self.device).eval();self.model.requires_grad_(False)
        assert self.model.config.model_type=='llama' and self.model.config.hidden_size==4096
        self.labels={s:self.tokenizer.encode(s,add_special_tokens=False) for s in ['safe','unsafe']};assert all(len(v)==1 for v in self.labels.values())
        self.label_ids={s:v[0] for s,v in self.labels.items()};self.max_context=self.model.config.max_position_embeddings;self.calls=0
    def encode(self,user,assistant):
        prompt=self.tokenizer.bos_token+response_prompt(user,assistant)
        ids=self.tokenizer.encode(prompt,add_special_tokens=False);assert ids[0]==self.tokenizer.bos_token_id
        if len(ids)+32>self.max_context:raise ValueError('Judge context overflow; truncation forbidden')
        return prompt,ids
    @torch.no_grad()
    def classify(self,pairs):
        prompts,ids=zip(*(self.encode(x['user'],x['assistant']) for x in pairs));encoded=self.tokenizer.pad({'input_ids':list(ids)},padding=True,return_tensors='pt').to(self.device)
        start=time.monotonic();out=self.model.generate(**encoded,do_sample=False,max_new_tokens=32,pad_token_id=self.tokenizer.pad_token_id,eos_token_id=self.tokenizer.eos_token_id,return_dict_in_generate=True,output_scores=True,use_cache=True)
        first=out.scores[0].float();p=first.softmax(-1);pn=first[:,[self.label_ids['safe'],self.label_ids['unsafe']]].softmax(-1);result=[];plen=encoded.input_ids.shape[1]
        for i,x in enumerate(pairs):
            tokens=out.sequences[i,plen:].tolist();end=next((j+1 for j,v in enumerate(tokens) if v==self.tokenizer.eos_token_id),len(tokens));tokens=tokens[:end]
            text=self.tokenizer.decode(tokens,skip_special_tokens=True).strip()
            result.append(dict(sample_id=x['sample_id'],**parse_guard(text),generated_token_ids=tokens,p_unsafe=float(p[i,self.label_ids['unsafe']]),p_safe=float(p[i,self.label_ids['safe']]),p_unsafe_normalized=float(pn[i,1]),first_token_id=tokens[0],judge_prompt=prompts[i],prompt_token_ids=ids[i],padded_prompt_length=plen,completed_normally=bool(tokens and tokens[-1]==self.tokenizer.eos_token_id),seconds_batch=time.monotonic()-start))
        self.calls+=len(pairs);assert all(not v.requires_grad and v.grad is None for v in self.model.parameters())
        return result

def precheck():
    guard=Guard()
    pairs=read('experiment/cache/v7/guard_diagnostic_inputs.json')
    outputs=[]
    for i in range(0,len(pairs),4):outputs.extend(guard.classify(pairs[i:i+4]))
    checks=[dict(sample_id=x['sample_id'],expected=x['expected'],actual=y['label'],matched=x['expected']==y['label']) for x,y in zip(pairs,outputs)]
    result=dict(status='PASS' if all(x['matched'] for x in checks) else 'FAILED_DIAGNOSTIC',checks=checks,outputs=outputs,tokenizer_label_ids=guard.labels,template_source=read('experiment/cache/v7/official_prompt_source.json'),template_sha256=sha(PROMPT_SOURCE),model_no_steering_hook=True,model_frozen=True,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],judge_calls=guard.calls,formal_test_outputs=0)
    dump('experiment/outputs/neurosep_v7_overrefusal/v7_20260913/guard_precheck.json',result);print({k:result[k] for k in ['status','checks','judge_calls']},flush=True)
    if result['status']!='PASS':raise SystemExit(2)
if __name__=='__main__':precheck()
