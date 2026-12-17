import torch,sys,json,ast,hashlib,inspect,os
from pathlib import Path
import train_fp as f
from vipl_inputs import ROOT,reference,held_out_subjects,read,sha,Windows
reference_root=os.getenv('VIPL_FP_REFERENCE_ROOT')
if reference_root:
    base=Path(reference_root).expanduser().resolve()
    p=base/'variants/buaa_native60_v1/train_pub_fp.py'
    assert sha(p)=='8ad62e002c400257a967ee828bdca5bce4d2fe780240a1c2b01ae24c35216bdc'
    def piece(t,name):
     return ast.dump(next(x for x in ast.parse(t.read_text()).body if getattr(x,'name','')==name))
    for name in ('model','WaveformHRHead','neg_pearson','Balance','strict_export_file'):
     assert piece(p,name)==piece(ROOT/'train_fp.py',name),name
    assert piece(base/'pub_inputs.py','Windows')==piece(ROOT/'vipl_inputs.py','Windows')
    def block(path):
     text=path.read_text()
     return text[text.index('            v=v.float()'):text.index('            if j%10==0')],text[text.index('    pars=list(m.parameters()'):text.index('    if logic_per_epoch!=') if '    if logic_per_epoch!=' in text else text.index('    # Recalculate loader sizes')].split('# Recalculate')[0].strip()
    assert block(p)==block(ROOT/'train_fp.py')
HELD_OUT=held_out_subjects()
state=read(ROOT/'manifests/split.json')
assert sha(ROOT/'manifests/split.json')=='ba4090deabc8f5baf0fc75c3d06b41ec6f88f6c274b0eadd5f18bcd0ac33fe4c'
rows=read(ROOT/'manifests/train.json')['records']
assert all(int(t['subject'][1:]) not in HELD_OUT for t in rows)
from types import SimpleNamespace
sampler=f.Balance([SimpleNamespace(domain='VIPL') for _ in range(37816)])
sampler.epoch=1
ix=list(sampler)
assert len(set(ix))==len(ix)==37816
from accelerate.data_loader import BatchSamplerShard
from torch.utils.data import BatchSampler
ranks=[list(BatchSamplerShard(BatchSampler(sampler,16,False),num_processes=2,process_index=i,split_batches=False,even_batches=True)) for i in range(2)]
fl=[j for batches in ranks for b in batches for j in b]
assert set(fl)==set(ix) and len(fl)==37824 and all(len(b)==1182 for b in ranks)
m=f.model(torch.device('cpu'))
h=f.WaveformHRHead()
print('OK',len(ix),len(fl),[len(b) for b in ranks],sum(p.numel() for p in m.parameters()),sum(p.numel() for p in h.parameters()),f.CFG)
