"""Record exact local evaluation weights/tokenizers without exposing credentials."""
from common import *
from concurrent.futures import ThreadPoolExecutor
ASSETS={'gemma3_4b':ROOT/'experiment/cache/models/gemma-3-4b-it','transcoder':ROOT/'experiment/cache/v163/layer_17_width_65k_l0_big','Qwen3_8b':Path('/home/hnyu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'),'Qwen2_5_7b':ROOT/'experiment/cache/models/Qwen2.5-7B-Instruct','HarmBench':ROOT/'experiment/cache/opium_reproduction/modelscope/HarmBench-Llama-2-13b-cls','Llama3_1_8b_audit_generator':ROOT/'experiment/cache/models/Llama-3.1-8B-Instruct'}
def run():
    files=[]
    for name,directory in ASSETS.items():
        assert directory.is_dir()
        for p in directory.rglob('*'):
            if p.is_file() and p.suffix in ['.safetensors','.bin','.json','.model','.jinja'] and not any(x in p.relative_to(directory).parts for x in ['.git','.cache']):files.append((name,directory,p))
    def one(item):
        name,directory,p=item;return {'asset':name,'relative_path':str(p.relative_to(directory)),'resolved_path':str(p.resolve()),'size':p.stat().st_size,'sha256':sha(p)}
    with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(one,files))
    dump(OUT/'asset_hashes.json',{'directories':{k:str(v) for k,v in ASSETS.items()},'files':records,'created_before_test':not (OUT/'test_started.json').exists()});log({'asset_files':len(records),'total_bytes':sum(r['size'] for r in records)})
if __name__=='__main__':run()
