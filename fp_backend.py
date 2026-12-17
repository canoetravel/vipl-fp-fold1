"""Load the pinned rPPG-Toolbox FP implementation from an external checkout."""
import hashlib
import os
from pathlib import Path
import sys

root = Path(os.environ['RPPG_TOOLBOX_ROOT']).expanduser().resolve()
model_files = {
    'FactorizePhys.py': '48c4f4dc0d7d117f7426f7ff09d7821081e34377737416a38361672d17672eb7',
    'FSAM.py': '1958265980756ab79a9e4154599ae118533c6dc7e3013458c88429fb9a273662',
}
for name, digest in model_files.items():
    file = root/'neural_methods/model/FactorizePhys'/name
    if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Expected the pinned rPPG-Toolbox implementation: {name}')
sys.path.insert(0, str(root))
from neural_methods.model.FactorizePhys.FactorizePhys import FactorizePhys, model_config
