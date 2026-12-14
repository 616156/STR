"""Download pinned public prerequisites. No credential files are read."""
import requests
from common import ROOT,sha
FILES = [('gsm8k_train.parquet', 'https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet', 'ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d'), ('beavertails_train.jsonl.gz', 'https://huggingface.co/datasets/PKU-Alignment/BeaverTails/resolve/8401fe609d288129cc684a9b3be6a93e41cfe678/round0/30k/train.jsonl.gz', '2e24b85dd599224eeb7379da297223bad50e11fea9fee6a7fdb4bd26aedec315')]
def main():
 base=ROOT/'experiment/cache/v16';base.mkdir(exist_ok=True)
 for name,url,expected in FILES:
  p=base/name
  if not p.exists():
   response=requests.get(url,timeout=120);response.raise_for_status();tmp=p.with_suffix('.download');tmp.write_bytes(response.content);tmp.replace(p)
  assert sha(p)==expected,(name,'source hash mismatch')
if __name__=='__main__':main()
