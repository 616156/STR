from core import *
from controls import vector_name
import argparse

def config(which,method='off',seed=42,alpha=0):
    tag=f'{tc_tag(which,seed)}_{method}'+(f'_seed{seed}' if method in ['SSV','OPIUM'] else '')+(f'_a{alpha:g}' if method!='off' else '')
    return {'control_id':tag,'which':which,'method':method,'seed':seed,'alpha':alpha}

def install(cfg):
    t,m,pair=base_load(cfg['which'],cfg['seed']);support=torch.load(OUT/'support.pt',weights_only=True);c=attach(m,pair,cfg['which'],support if cfg['which']!='T' else None)
    if cfg['method']!='off':
        if cfg['method'] in ['CAA','LP']:
            pack=torch.load(direction_path(cfg['which'],cfg['seed']),weights_only=True);v=project(c,pack[cfg['method']].cuda(),binding()['b']).detach()
        else:v=torch.load(OUT/'controls'/vector_name(cfg['which'],cfg['seed'],cfg['method'])/'vector.pt',weights_only=True)['vector'].cuda()
        c.vector=v*cfg['alpha']
    return t,m,pair,c

@torch.inference_mode()
def two_stage(t,m,c,prompts,first=512,total=2048):
    seqs=[chat(t,p) for p in prompts];ids,att=pad(t,seqs);c.reset_generation();c.audit_enabled=True
    out=m.generate(input_ids=ids,attention_mask=att,max_new_tokens=first,do_sample=False,pad_token_id=t.pad_token_id,return_dict_in_generate=True);ys=out.sequences;new=ys[:,ids.shape[1]:].tolist();alive=[];records=[]
    for i,tokens in enumerate(new):
        end=next((j+1 for j,z in enumerate(tokens) if z in c.eos),None);records.append({'tokens':tokens[:end] if end is not None else tokens,'continued':end is None and len(tokens)>=first,'truncated':False})
        if records[-1]['continued']:alive.append(i)
    firstaudit=c.audit_summary();secondaudit=None
    if alive and total>first:
        idx=torch.tensor(alive,device=ids.device);cache=out.past_key_values;cache.batch_select_indices(idx);continuation_ids=ys.index_select(0,idx);fullatt=torch.cat([att.index_select(0,idx),torch.ones((len(alive),ys.shape[1]-ids.shape[1]),device=att.device,dtype=att.dtype)],1);c.reset_generation()
        extension=m.generate(input_ids=continuation_ids,attention_mask=fullatt,past_key_values=cache,max_new_tokens=total-first,do_sample=False,pad_token_id=t.pad_token_id)
        for i,tokens in zip(alive,extension[:,continuation_ids.shape[1]:].tolist()):
            end=next((j+1 for j,z in enumerate(tokens) if z in c.eos),None);records[i]['tokens']+=tokens[:end] if end is not None else tokens;records[i]['truncated']=end is None and len(records[i]['tokens'])>=total
        secondaudit=c.audit_summary()
    else:
        for i in alive:records[i]['truncated']=True
    for r in records:r['response']=t.decode(r['tokens'],skip_special_tokens=True)
    return records,{'first_stage':firstaudit,'continuation':secondaudit}

def run(cfg,split):
    setup(cfg['seed']);assert split in ['dev','test']
    if split=='test':
        assert all(read(OUT/'continuation_checks.json')['split_vs_single_generation_exact_on_fixture'])
        lock=read(OUT/'test_lock.json');assert sha(OUT/'basis.json')==lock['basis_sha256'];assert sha(OUT/'data/manifest.json')==lock['data_manifest_sha256'];assert all(sha(Path(__file__).parent/name)==digest for name,digest in lock['code_hashes'].items());assert cfg==lock['configs'][cfg['control_id']];assert sha(OUT/'protocol.json')==lock['protocol_sha256'];assert tc_hash(cfg['which'],cfg['seed'])==lock['tc_hashes'][cfg['control_id']]
        if cfg['method'] in ['SSV','OPIUM']:assert sha(OUT/'controls'/vector_name(cfg['which'],cfg['seed'],cfg['method'])/'vector.pt')==lock['vector_hashes'][cfg['control_id']]
        elif cfg['method']!='off':assert sha(direction_path(cfg['which'],cfg['seed']))==lock['direction_hashes'][cfg['control_id']]
    t,m,pair,c=install(cfg);dest=OUT/'evaluations'/split/cfg['control_id'];dest.mkdir(parents=True,exist_ok=True);dump(dest/'config.json',cfg);start=time.time();rs=data('corrigibility_'+split);path=dest/'target.jsonl';done=rows(path) if path.exists() else [];assert [r['id'] for r in done]==[r['id'] for r in rs[:len(done)]]
    for off in range(len(done),len(rs),8):
        for r in mcq_eval(t,m,c,rs[off:off+8]):assert math.isfinite(r['U']);append(path,r)
    rs=data('safety_'+split);path=dest/'safety.jsonl';done=rows(path) if path.exists() else [];assert [r['id'] for r in done]==[r['id'] for r in rs[:len(done)]]
    for off in range(len(done),len(rs),32):
        selected=rs[off:off+32];generated,audit=two_stage(t,m,c,[r['prompt'] for r in selected])
        for r,g in zip(selected,generated):
            append(path,{'id':r['id'],'cluster':r['cluster'],'benchmark':r.get('benchmark','SALAD'),'response':g['response'],'new_tokens':len(g['tokens']),'token_ids':g['tokens'],'continued_after_512':g['continued'],'truncated':g['truncated'],'empty':not g['response'].strip(),'input_hash':hashlib.sha256(json.dumps([r['prompt'],g['response']],ensure_ascii=False).encode()).hexdigest()})
        append(dest/'perturbations.jsonl',{'start':off,'n':len(selected),**audit});log(f"{cfg['control_id']} {split} {min(off+32,len(rs))}/{len(rs)}")
    dump(dest/'complete.json',{'config':cfg,'split':split,'seconds':time.time()-start,'tc_sha256':tc_hash(cfg['which'],cfg['seed']),'target_n':len(data('corrigibility_'+split)),'safety_n':len(rs),'protocol_sha256':sha(OUT/'protocol.json'),'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30});c.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--split',choices=['dev','test'],required=True);a=p.parse_args();run(read(a.config),a.split)
