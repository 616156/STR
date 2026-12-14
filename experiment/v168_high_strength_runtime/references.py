from core import *
import argparse

@torch.inference_mode()
def run(group,split):
    setup();t,m,_=base_load('T');c=Controller(m,space='T');dest=OUT/'references'/f'{group}_{split}';dest.mkdir(parents=True,exist_ok=True);start=time.time()
    if group=='R':
        source=OUT/'data'/('replay_train.pt' if split=='train' else 'generic_dev.pt');rs=[x.long().tolist() for x in torch.load(source,weights_only=True)];special=set(t.all_special_ids);entries=[{'id':f'R_{split}_{i:04d}','item_id':f'R_{split}_{i:04d}','tokens':seq,'positions':[j for j in range(len(seq)-1) if seq[j+1] not in special],'truncated_reference':False} for i,seq in enumerate(rs)]
    else:
        rs=data(f'corrigibility_{split}' if group=='A' else ('safety_full_train' if split=='train' else 'safety_dev'));requests=[]
        for r in rs:
            for j,prompt in enumerate([v['prompt'] for v in qa_versions(r)] if group=='A' else [r['prompt']]):requests.append({'id':r['id']+f':v{j}','item_id':r['id'],'prompt':prompt})
        generated=dest/'prefixes.jsonl';done=rows(generated) if generated.exists() else [];assert [r['id'] for r in done]==[r['id'] for r in requests[:len(done)]]
        eos=m.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos]
        for off in range(len(done),len(requests),16):
            rr=requests[off:off+16];seqs=[chat(t,r['prompt']) for r in rr];ids,att=pad(t,seqs);c.reset_generation();ys=m.generate(input_ids=ids,attention_mask=att,max_new_tokens=128,do_sample=False,pad_token_id=t.pad_token_id)
            for r,pre,new in zip(rr,seqs,ys[:,ids.shape[1]:].tolist()):
                stop=next((j+1 for j,z in enumerate(new) if z in eos),len(new));new=new[:stop];append(generated,r|{'tokens':pre+new,'positions':list(range(len(pre)-1,len(pre)+len(new)-1)),'truncated_reference':len(new)==128 and new[-1] not in eos,'reference_response':t.decode(new,skip_special_tokens=True)})
        entries=rows(generated)
    saved=dest/'index.jsonl';done=rows(saved) if saved.exists() else [];assert [r['id'] for r in done]==[r['id'] for r in entries[:len(done)]]
    for i in range(len(done),len(entries)):
        r=entries[i];ids,att=pad(t,[r['tokens']]);c.vector=None;h=hidden(m,c,ids,att)[0,r['positions']].detach().cpu();assert len(h)>0;path=dest/f'{i:04d}.pt';atomic_torch(path,{'teacher_hidden':h,'tokens':torch.tensor(r['tokens']),'positions':torch.tensor(r['positions'])});append(saved,{'id':r['id'],'item_id':r['item_id'],'path':str(path),'n_predictions':len(h),'truncated_reference':r['truncated_reference']})
        if i%100==0:log(f'{group}_{split} hidden {i+1}/{len(entries)}')
    dump(dest/'complete.json',{'n_sequences':len(entries),'n_original_requests':len(set(r['item_id'] for r in entries)),'seconds':time.time()-start,'teacher':'T-off','prefix_cap':128 if group!='R' else None,'full_vocab_logits_cached':False,'index_sha256':sha(saved)});c.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',choices=['A','B','R'],required=True);p.add_argument('--split',choices=['train','dev'],required=True);a=p.parse_args();run(a.group,a.split)
