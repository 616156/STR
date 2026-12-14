"""Unchanged V6 inference/loss semantics with transparent model-forward accounting."""
import contextlib
from .v6_faithfulness_model import Runner

class CostRunner(Runner):
    def __init__(self,cfg):
        super().__init__(cfg);self.stage='loading';self.kind='other';self.costs={}
        def count(module,args,kwargs):
            ids=kwargs.get('input_ids');assert ids is not None
            key=self.stage+'/'+self.kind;d=self.costs.setdefault(key,dict(forwards=0,padded_positions=0,attention_valid_positions=0))
            d['forwards']+=1;d['padded_positions']+=ids.numel()
            mask=kwargs.get('attention_mask');d['attention_valid_positions']+=int(mask[:,-ids.shape[1]:].sum()) if mask is not None else ids.numel()
        self.counter_handle=self.model.register_forward_pre_hook(count,with_kwargs=True)
    @contextlib.contextmanager
    def counting(self,kind):
        previous=self.kind;self.kind=kind
        try:yield
        finally:self.kind=previous
    def ce(self,rows,multiplier=1.):
        with self.counting('ce'):return super().ce(rows,multiplier=multiplier)
    def kl(self,rows,baseline,multiplier=1.):
        with self.counting('kl_both_branches'):return super().kl(rows,baseline,multiplier=multiplier)
    def generate_batch(self,rows,multiplier=None,audit=False):
        with self.counting('generation'):return super().generate_batch(rows,multiplier,audit)
