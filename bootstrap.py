"""Rebuild the upstream components locally using pinned, verified files."""
from pathlib import Path
import hashlib, ast, subprocess, sys, os, urllib.request

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def lock(name, files):
    Path(name).write_text(''.join(f'{sha(p)}  {p}\n' for p in files))

def sources():
    for line in Path('sources.sha256').read_text().splitlines():
        digest, name=line.split()
        p=Path(name)
        vital=name.startswith('reference/')
        repo='XiaoYANG274/VITAL/76de840a3c4dc2c64d085659d39c0ff825b45a77' if vital else 'PhysiologicAILab/FactorizePhys/7c5ca93e372dd9cfd816a812f22c01bcdbf44fda'
        rel='vital/trainers/factorizephys.py' if vital else name
        if not p.exists():
            p.parent.mkdir(parents=True,exist_ok=True)
            local=os.getenv('VITAL_SOURCE' if vital else 'FP_SOURCE')
            if local:
                data=(Path(local)/rel).read_bytes()
            else:
                with urllib.request.urlopen('https://raw.githubusercontent.com/'+repo+'/'+rel,timeout=60) as f:
                    data=f.read()
            if hashlib.sha256(data).hexdigest()!=digest: raise ValueError('Wrong upstream revision: '+name)
            p.write_bytes(data)
        if sha(p)!=digest: raise ValueError('Unexpected local source: '+name)
    def extract(path, name):
        import textwrap
        s=Path(path).read_text()
        fn,=[v for v in ast.walk(ast.parse(s)) if isinstance(v,ast.FunctionDef) and v.name==name]
        return textwrap.dedent(''.join(s.splitlines(True)[fn.lineno-1:fn.end_lineno]))
    Path('official_windows.py').write_text('import numpy as np\nimport torch\n\n'+extract('dataset/data_loader/BaseLoader.py','chunk')+'\n'+extract('evaluation/metrics.py','_reform_data_from_dict'))
    subprocess.run([sys.executable,'adapt.py'],check=True)
    subprocess.run(['sha256sum','-c','generated.sha256'],check=True)

if __name__=='__main__':
    if not __debug__: sys.exit('Use Python without -O')
    if Path('checkpoints').exists() and any(Path('checkpoints').iterdir()):
        sys.exit('Use launch.py to resume an existing run.')
    sources()
    if '--sources-only' in sys.argv: sys.exit()
    from prepare import root,build
    for d in ('logs','checkpoints','evaluation_out','losses'):
        Path(d).mkdir(exist_ok=True)
    lock('folds.sha256',[root/'VIPL_fold'/f'fold{i}.mat' for i in range(1,6)])
    build()
    lock('manifest.sha256',[Path('manifest.json')])
    if Path('arm').is_file():
        import numpy as np
        from fft_hr import bpm
        from evaluation.post_process import calculate_metric_per_video
        for n in (160,480,800,960):
            x=np.sin(2*np.pi*1.25*np.arange(n)/30)
            gt,pr,*_=calculate_metric_per_video(x,x,fs=30,diff_flag=False,hr_method='FFT')
            assert gt==pr==bpm(x)
        Path('logs/parity.ok').write_text('Synthetic FFT parity checked\n')
        subprocess.run([sys.executable,'build_hr.py'],check=True)
        lock('train_hr.sha256',[Path('train_hr.csv')])
