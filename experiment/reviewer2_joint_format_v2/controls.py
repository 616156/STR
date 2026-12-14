"""New-task CAA / structural SSV / trajectory OPIUM, never test-tuned."""
from runtime import *
import argparse,math

def chunks(xs,n):
 for j in range(0,len(xs),n):yield xs[j:j+n]
def load_rows(split):return rows(OUT/'data'/f'{split}.jsonl')

@torch.no_grad()
def directions(s,batch=4):
 path=direction_path(s.which,s.seed);done=path.with_suffix('.json')
 if path.exists() and done.exists():return read(done)
 rs=load_rows('A_train');vectors=[];s.c.vector=None;s.c.capture=True
 for group in chunks(rs,batch):
  vals=[]
  for key in ('format_prompt','plain_prompt'):
   seq=[chat(s.t,r[key]) for r in group];ids,att=pad(s.t,seq);s.c.set_batch([ids.shape[1]-1]*len(seq))
   forward_hidden(s,{'ids':ids,'att':att,'boundaries':s.c.boundaries})
   vals.append((s.c.last_dense if s.which=='T' else s.c.last_latent).float().cpu())
  vectors.append(vals[0]-vals[1]);print('DIRECTION',s.which,len(vectors)*batch,flush=True)
 raw=torch.cat(vectors).mean(0);s.c.capture=False;s.c.last_latent=None;s.c.last_dense=None
 if s.which=='T':
  b=float(raw.norm());assert b>0;dump(OUT/'basis.json',{'b':b,'source':'T format_prompt-minus-plain_prompt last native assistant-prefix token mean','n':len(rs),'train_sha256':sha(OUT/'data/A_train.jsonl')})
 else:
  b=read(OUT/'basis.json')['b']
  if s.which=='F':
   score=raw.abs()*s.tc.w_dec.detach().norm(dim=1).cpu();indices=torch.argsort(score,descending=True,stable=True)[:256];assert len(indices)==256
   if (OUT/'support.pt').exists():assert torch.equal(torch.load(OUT/'support.pt',weights_only=True),indices)
   else:atomic_torch(indices,OUT/'support.pt')
   dump(OUT/'support.json',{'K':256,'indices':indices.tolist(),'ranking':'abs(mean positive-negative latent)*decoder row L2; stable descending','full_latent_size':len(raw),'source_tc_sha256':sha(TC_PATH),'A_train_sha256':sha(OUT/'data/A_train.jsonl')})
   s.c.indices=indices.cuda()
  raw=raw[s.c.indices.cpu()]
 pack={'raw':raw,'b':b,'which':s.which,'seed':s.seed,'n':len(rs),'train_sha256':sha(OUT/'data/A_train.jsonl'),'representation':'layer17 block output' if s.which=='T' else 'pre-intervention TC latent at selected support','tc_sha256':sha(s.tc_source) if s.tc_source else None}
 atomic_torch(pack,path);meta={k:v for k,v in pack.items() if k!='raw'};meta.update({'raw_norm':float(raw.norm()),'unit_physical_norm':float(s.c.norm(project(s.c,raw.cuda(),b))), 'path_sha256':sha(path),'runtime_sha256':sha(Path(__file__).with_name('runtime.py'))});dump(done,meta);return meta

@torch.no_grad()
def hidden_reference(s,rs,mask_key,vector,batch=2):
 result={};s.c.vector=vector
 for group in chunks(rs,batch):
  bt=build_trajectory(s.t,group);h=forward_hidden(s,bt,layer=MATCH)[:,:-1]
  for row,hh,mask in zip(group,h,bt[mask_key]):result[row['id']]=hh[mask].detach().cpu()
 return result

def fit(s,method,seed=42,alpha=1,micro=2):
 assert method in ('SSV','OPIUM') and alpha==1,'only fixed alpha1 fit is predeclared'
 p=control_path(s.which,method,seed);done=p.parent/'complete.json'
 if done.exists():assert p.exists();return read(done)
 p.parent.mkdir(parents=True,exist_ok=True);start=time.monotonic();setup(seed)
 pack=torch.load(direction_path(s.which,s.seed),map_location='cuda',weights_only=True);b=float(pack['b']);caa=project(s.c,pack['raw'].float(),b).detach();v=torch.nn.Parameter(caa.clone());optimizer=torch.optim.Adam([v],lr=.01)
 A=load_rows('A_train');B=load_rows('B_train');dev=load_rows('A_dev');assert len(A)==len(B)==128
 refsA=refsB=None
 if method=='OPIUM':
  refsA=hidden_reference(s,A,'structure_mask',caa,batch=micro);refsB=hidden_reference(s,B,'content_mask',None,batch=micro)
 log=p.parent/'training.jsonl';assert not log.exists(),'partial fit requires explicit recovery; no overwrite'
 epochs=10 if method=='SSV' else 20;best=float('inf');best_epoch=None;step=0;history=[]
 for epoch in range(1,epochs+1):
  rng=random.Random(seed*1000+epoch);ai=list(range(len(A)));bi=list(range(len(B)));rng.shuffle(ai);rng.shuffle(bi)
  for offset in range(0,len(A),16):
   aa=[A[i] for i in ai[offset:offset+16]];bb=[B[i] for i in bi[offset:offset+16]];optimizer.zero_grad(set_to_none=True);s.c.vector=v*alpha;la=lb=0.
   for group in chunks(aa,micro):
    s.c.vector=v*alpha
    bt=build_trajectory(s.t,group)
    if method=='SSV':loss=format_loss(s,bt)
    else:loss=masked_mse(forward_hidden(s,bt,layer=MATCH),[refsA[r['id']] for r in group],bt['structure_mask'])
    w=len(group)/len(aa);(loss*w).backward();la+=float(loss.detach())*w
   if method=='OPIUM':
    for group in chunks(bb,micro):
     s.c.vector=v*alpha
     bt=build_trajectory(s.t,group);loss=masked_mse(forward_hidden(s,bt,layer=MATCH),[refsB[r['id']] for r in group],bt['content_mask']);w=len(group)/len(bb);(15*loss*w).backward();lb+=float(loss.detach())*w
   assert v.grad is not None and bool(torch.isfinite(v.grad).all());gn=float(v.grad.norm());optimizer.step()
   with torch.no_grad():v.copy_(project(s.c,v,b))
   step+=1;record={'epoch':epoch,'step':step,'A':la,'B':lb,'total':la+15*lb,'grad_norm':gn,'nominal_norm':float(s.c.norm(v).detach()),'A_ids':[r['id'] for r in aa],'B_ids':[r['id'] for r in bb] if method=='OPIUM' else [],'trained_alpha':alpha}
   with open(log,'a') as f:f.write(json.dumps(record)+'\n')
   print('TRAIN',s.which,method,seed,step,la,lb,flush=True)
  if method=='SSV':
   with torch.no_grad():
    s.c.vector=v*alpha;vals=[]
    for group in chunks(dev,micro):vals.extend(format_loss(s,build_trajectory(s.t,group),reduction='none').cpu().tolist())
    dv=sum(vals)/len(vals);history.append({'epoch':epoch,'A_dev_CE':dv})
    if dv<best:best=dv;best_epoch=epoch;atomic_torch({'vector':v.detach().cpu().clone(),'b':b,'trained_alpha':alpha,'selected_epoch':epoch},p)
  else:best_epoch=epoch
 if method=='OPIUM':atomic_torch({'vector':v.detach().cpu().clone(),'b':b,'trained_alpha':alpha,'selected_epoch':epochs},p)
 assert step==(80 if method=='SSV' else 160)
 meta={'which':s.which,'method':method,'seed':seed,'trained_alpha':alpha,'updates':step,'epochs':epochs,'batch_A':16,'batch_B':16 if method=='OPIUM' else None,'microbatch':micro,'lr':.01,'lambda_B':15 if method=='OPIUM' else None,'selection':'min A_dev structure CE' if method=='SSV' else 'last fixed-budget update','selected_epoch':best_epoch,'dev_history':history,'seconds':time.monotonic()-start,'vector_sha256':sha(p),'direction_sha256':sha(direction_path(s.which,s.seed)),'tc_sha256':sha(s.tc_source) if s.tc_source else None,'data_sha256':{k:sha(OUT/'data'/f'{k}.jsonl') for k in ('A_train','B_train','A_dev')},'source_hashes':{x:sha(Path(__file__).with_name(x)) for x in ('runtime.py','controls.py')}}
 dump(done,meta);return meta

def main():
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['directions','fit']);ap.add_argument('--which',choices=['T','F','S'],required=True);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--method',choices=['SSV','OPIUM']);ap.add_argument('--alpha',type=float,default=1);ap.add_argument('--micro',type=int,default=2);args=ap.parse_args();s=load_model(args.which,args.seed)
 print(json.dumps(directions(s) if args.mode=='directions' else fit(s,args.method,args.seed,args.alpha,args.micro)),flush=True)
if __name__=='__main__':main()
