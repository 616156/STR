"""Hash input artifacts and dependency versions without reading credentials."""
import importlib.metadata,platform,subprocess
from .v12_common import *
def snapshot():
    model=ROOT/cfg()['model']['path'];files=[p for p in model.rglob('*') if p.is_file() and p.suffix in ['.json','.model','.safetensors']]
    manifest=dict(model=cfg()['model'],model_files={str(p.relative_to(model)):sha(p) for p in files},python=platform.python_version(),packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()},hardware=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,driver_version','--format=csv,noheader'],text=True),code={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'experiment/src').glob('v12*.py')},protocol_sha256=sha(ROOT/'NeuroSep_V12_SAE_Causal_Protection_Experiment_CodexCLI.md'),config_sha256=sha(CONFIG))
    dump(out()/'runtime_manifest.json',manifest)
if __name__=='__main__':snapshot()
