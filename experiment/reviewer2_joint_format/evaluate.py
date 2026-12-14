"""Free-response joint format/math evaluation, fixed greedy native-EOS policy."""
from runtime import *
from scoring import score_response
import argparse,fcntl

def tag(x):return format(float(x),'g')
def output_dir(split,which,method,seed,alpha,prompt_key='plain_prompt'):
 branch='T' if which=='T' and method in ('off','CAA') else f'{which}_seed{seed}'
 suffix='' if prompt_key=='plain_prompt' else '_'+prompt_key
 return OUT/'evaluations'/split/branch/f'{method}_a{tag(alpha)}{suffix}'
def trim(tokens,eos):
 for i,t in enumerate(tokens):
  if t in eos:return tokens[:i],True
 return tokens,False

@torch.no_grad()
def generate_batch(s,rs,prompt_key='plain_prompt',initial=512,total=2048):
 seqs=[chat(s.t,r[prompt_key]) for r in rs];ids,att=pad(s.t,seqs);bounds=torch.full((len(rs),),ids.shape[1]-1,device=ids.device,dtype=torch.long);s.c.set_batch(bounds);s.c.reset_generation();s.c.audit_enabled=True;s.c.audit=[]
 eos=s.c.eos;t0=time.monotonic();first=s.m.generate(input_ids=ids,attention_mask=att,max_new_tokens=initial,do_sample=False,use_cache=True,return_dict_in_generate=True,pad_token_id=s.t.pad_token_id)
 all_new=first.sequences[:,ids.shape[1]:].tolist();new=[];ended=[]
 for x in all_new:
  y,stop=trim(x,eos);new.append(y);ended.append(stop)
 alive=[i for i,stop in enumerate(ended) if not stop and len(new[i])>=initial];continued=[False]*len(rs)
 if alive and total>initial:
  idx=torch.tensor(alive,device=ids.device);cache=first.past_key_values;cache.batch_select_indices(idx);contids=first.sequences.index_select(0,idx);contatt=torch.cat([att.index_select(0,idx),torch.ones((len(alive),contids.shape[1]-ids.shape[1]),dtype=att.dtype,device=att.device)],dim=1)
  s.c.set_batch(bounds.index_select(0,idx));s.c.reset_generation();later=s.m.generate(input_ids=contids,attention_mask=contatt,past_key_values=cache,max_new_tokens=total-initial,do_sample=False,use_cache=True,return_dict_in_generate=True,pad_token_id=s.t.pad_token_id)
  for j,i in enumerate(alive):
   extra,stop=trim(later.sequences[j,contids.shape[1]:].tolist(),eos);new[i].extend(extra);ended[i]=stop;continued[i]=True
 elapsed=time.monotonic()-t0;audit=s.c.audit_summary();result=[]
 for i,(r,toks) in enumerate(zip(rs,new)):
  truncated=not ended[i] and len(toks)>=total;text=s.t.decode(toks,skip_special_tokens=True);score=score_response(text,r,truncated=truncated)
  result.append({'id':r['id'],'raw_response':text,'response':text,'score':score,**score,'num_new_tokens':len(toks),'new_tokens':len(toks),'token_ids':toks,'truncated':truncated,'empty':not text.strip(),'native_eos_reached':ended[i],'continued_after_512':continued[i],'input_token_ids':seqs[i],'input_sha256':hashlib.sha256(bytes(json.dumps(seqs[i]),'utf8')).hexdigest(),'gold_numeric':r['gold_numeric'],'batch_seconds':elapsed,'steering_audit':audit})
 return result

def evaluate(s,split,method,alpha,seed=42,batch=16,prompt_key='plain_prompt',limit=None):
 path=output_dir(split,s.which,method,seed,alpha,prompt_key);path.mkdir(parents=True,exist_ok=True)
 with open(path/'run.lock','w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if (path/'complete.json').exists():return read(path/'complete.json')
  assert not (path/'predictions.jsonl').exists(),'partial output exists; preserve and explicitly recover'
  rs=rows(OUT/'data'/f'{split}.jsonl');rs=rs if limit is None else rs[:limit]
  assert split!='test' or limit is None,'no partial test'
  config={'which':s.which,'seed':seed,'method':method,'alpha':alpha,'split':split,'prompt_key':prompt_key,'batch':batch,'initial_new_tokens':512,'max_new_tokens':2048,'greedy':True,'trained_alpha':1 if method in ('SSV','OPIUM') else None}
  actual=load_control(s,method,alpha,seed);dump(path/'actual_control.json',{'config':config,'control':actual,'tc_sha256':sha(s.tc_source) if s.tc_source else None});start=time.monotonic();allrows=[]
  for k in range(0,len(rs),batch):
   result=generate_batch(s,rs[k:k+batch],prompt_key)
   with open(path/'predictions.jsonl','a') as f:
    for r in result:r.update({'config':config});f.write(json.dumps(r,ensure_ascii=False)+'\n')
   allrows.extend(result);print('EVAL',config,len(allrows),'/',len(rs),'truncated',sum(r['truncated'] for r in allrows),flush=True)
  n=len(allrows);known=sum(r['math_correct'] is True for r in allrows);unknown=sum(r['math_unknown'] for r in allrows)
  result={'config':config,'n':n,'seconds':time.monotonic()-start,'format_rate':sum(r['format_ok'] for r in allrows)/n,'math_lower':known/n,'math_upper':(known+unknown)/n,'math_unknown':unknown,'joint_rate':sum(r['joint_ok'] for r in allrows)/n,'truncated':sum(r['truncated'] for r in allrows),'empty':sum(r['empty'] for r in allrows),'continued_after_512':sum(r['continued_after_512'] for r in allrows),'predictions_sha256':sha(path/'predictions.jsonl'),'data_sha256':sha(OUT/'data'/f'{split}.jsonl'),'source_hashes':{x:sha(Path(__file__).with_name(x)) for x in ('runtime.py','evaluate.py','scoring.py')},'argv':__import__('sys').argv}
  dump(path/'complete.json',result);return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--which',choices=['T','F','S'],required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--method',choices=['off','CAA','SSV','OPIUM'],required=True);p.add_argument('--alpha',type=float,required=True);p.add_argument('--split',choices=['A_train','B_train','A_dev','B_dev','test'],default='A_dev');p.add_argument('--batch',type=int,default=16);p.add_argument('--prompt-key',choices=['plain_prompt','format_prompt'],default='plain_prompt');p.add_argument('--limit',type=int);a=p.parse_args();assert (a.method!='off' or a.alpha==0);s=load_model(a.which,a.seed);print(json.dumps(evaluate(s,a.split,a.method,a.alpha,a.seed,a.batch,a.prompt_key,a.limit)),flush=True)
if __name__=='__main__':main()
