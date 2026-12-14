"""Read-only inputs and separate outputs for the frozen alpha=2 evaluation."""
from pathlib import Path
import hashlib
import json

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT / 'experiment/outputs/opium_test_alpha2_20261109'
REVIEW = ROOT / 'experiment/outputs/review_20261106/strength_sweep'

def read(path):
    return json.loads(Path(path).read_text())

def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)

def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(value, ensure_ascii=False) + '\n')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
