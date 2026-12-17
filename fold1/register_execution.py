"""Bind the local checkout and interpreter to the unchanged FP execution checks."""
import hashlib
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
with (root / 'execution.example.json').open() as f:
    cfg = json.load(f)
cfg['root'] = str(root)
cfg['python'] = sys.executable
cfg['programs'] = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in cfg['programs']}
with (root/'execution.json').open('x') as f:
    json.dump(cfg,f,indent=2)
    f.write('\n')
