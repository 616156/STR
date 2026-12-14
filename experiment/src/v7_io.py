"""V7 JSONL reader: U+2028/U+2029 inside JSON strings are not record delimiters."""
import json
from pathlib import Path
from .v6_faithfulness_metrics import dump,read,sha,write_rows

def read_rows(path):
 with Path(path).open(encoding='utf-8') as stream:
  return [json.loads(line) for line in stream if line.strip()]
