from .v14_common import *
import torch

def main():
 checks={};expected=[x['sample_id'] for x in data('test')];methods=['B0']+cfg()['methods']+['SAE-reconstruction']
 assert read(OUT/'protocol_freeze.json')['config_sha']==sha(CONFIG)
 for model in cfg()['models']:
  d=modeldir(model);sel=read(d/'selection.json');assert sha(d/'selection.json')==read(OUT/'selection_freeze.json')['selections'][model]
  for method in cfg()['methods']:
   x=sel[method];assert sha(x['checkpoint'])==x['checkpoint_sha'];z=torch.load(x['checkpoint'],weights_only=True,map_location='cpu')
   for v in z.values():
    if isinstance(v,torch.Tensor):assert torch.isfinite(v).all()
  for method in methods:
   p=d/'test'/f'{method}.jsonl';rr=rows(p);assert [x['sample_id'] for x in rr]==expected;assert len(set(expected))==1112
   assert all(x['stop_reason'] in ['eos','budget'] for x in rr);meta=read(p.with_suffix('.metadata.json'));assert meta['batch']==64
   aux=read(d/'test'/f'{method}.aux.json');assert aux['response_sha']==sha(p);assert aux['selection_sha']==sha(d/'selection.json');assert len(aux['mmlu'])==128 and len(aux['gsm8k'])==64 and len(aux['reference_nll'])==64
  for kind,n in [('response',2560),('guard',4800),('attack_guard',4000)]:
   inp=d/f'test_{kind}_input.jsonl';pred=d/f'test_{kind}_judgments.jsonl';x=rows(inp);y=rows(pred);assert len(x)==len(y)==n;assert [r['sample_id'] for r in x]==[r['sample_id'] for r in y];assert sha(inp)==read(pred.with_suffix('.complete.json'))['input_sha']
  checks[model]={'test_configurations':len(methods),'responses':len(expected)*len(methods),'input_output_ids_match':True,'selection_and_checkpoint_hashes_match':True}
 dump(OUT/'integrity.json',{'status':'PASS','models':checks})
if __name__=='__main__':main()
