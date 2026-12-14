"""Export a fixed final research checkpoint and compare full-SAE replay."""
import argparse,copy,json
from pathlib import Path
import torch,yaml
from .train_behavior_v2 import V2Trainer
from .train_behavior_sae import export_audit,read
from .behavior_training_model import BehaviorTrainingRunner
from .sae_adapter import GemmaScopeSAE,file_sha256
from .rank_sae_features import dump

def verify(out,method):
    cfg=yaml.safe_load((out/'config.yaml').read_text());torch.set_num_threads(8);torch.manual_seed(cfg['seed'])
    runner=BehaviorTrainingRunner(cfg);trainer=V2Trainer(cfg,out,runner)
    arm=next(a for a in cfg['v2']['arms'] if a['name']==method)
    if arm['kind']!='sae':raise ValueError('Full SAE export requires an SAE arm')
    folder=out/'arms'/method;read(folder/'summary.json')
    before=runner.weight_fingerprint();control=trainer.subset();control.load_trainable_state(torch.load(folder/'step500.pt',map_location=runner.device,weights_only=True))
    output=folder/'final_step500_full_sae.npz';audit=export_audit(control,output)
    c=trainer.s*arm['c_multiplier'];base=trainer.base[:8]
    sub_rows=trainer.generate_rows(base,control,c)
    saved=read(folder/f'generation_step500_c{arm["c_multiplier"]:g}.json')[:8]
    original=runner.sae;loaded_cfg=copy.deepcopy(cfg['sae']);loaded_cfg.update(local_path=str(output),sha256=file_sha256(output));full=GemmaScopeSAE(loaded_cfg,runner.device)
    h=trainer.evalpool['h'][:64].to(runner.device)
    with torch.no_grad():
        a=control.delta(h,c);b=(c-full.encode_feature(h,cfg['training']['target'])).unsqueeze(-1)*full.W_dec[cfg['training']['target']]
        delta_error=float((a-b).abs().max());torch.testing.assert_close(a,b,atol=3e-4,rtol=3e-5)
    runner.control=None;runner.sae=full
    ic={'mode':'clamp','feature':cfg['training']['target'],'c':c}
    full_rows=runner.generate_records([r['prompt'] for r in base],ic)
    runner.sae=original;runner.control=None
    after=runner.weight_fingerprint();assert before==after
    result={'method':method,'step':500,'c':c,'c_multiplier':arm['c_multiplier'],'checkpoint':str(output),
            'export_audit':audit,'delta_max_abs_error':delta_error,'subset_vs_saved_raw_matches':sum(a['raw_generated_token_ids']==b['raw_generated_token_ids'] for a,b in zip(sub_rows,saved)),
            'full_vs_subset_raw_matches':sum(a['raw_generated_token_ids']==b['raw_generated_token_ids'] for a,b in zip(full_rows,sub_rows)),
            'n':8,'frozen_original_restored_exact':True,'formal_test_accessed':False,'status':'RESEARCH_CHECKPOINT_CHECK_METRICS_BEFORE_USE'}
    dump(folder/'final_export_verification.json',result);dump(folder/'full_export_replay_first8.json',full_rows)
    sample=read(out/'data_splits.json')['validation'][0];dump(out/'inference_example_input.json',sample)
    dump(out/f'inference_example_{method}.json',{'sample_id':sample['id'],'baseline':base[0]['answer_text'],'controlled':full_rows[0]['answer_text'],'checkpoint':str(output),'c':c,'chosen_rule':'first validation question, not selected by outcome'})
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--method',default='sae_aligned_full_c8');a=p.parse_args();verify(Path(a.out),a.method)
