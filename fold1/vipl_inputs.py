"""Fold 1 only. The training entry can open only the four training folds."""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib, json, math, os, re
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.io import loadmat

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
AUTHOR="76de840a3c4dc2c64d085659d39c0ff825b45a77"
TOOLBOX_COMMIT="b7500b848f84ad7f86e277b4612563b69f4f88f9"
N=160
STRIDE=36
ORDER=('VIPL',)
TARGET='VIPL-HR/fold1'
SPLIT_SHA='ba4090deabc8f5baf0fc75c3d06b41ec6f88f6c274b0eadd5f18bcd0ac33fe4c'
PINS={'train':'80b68d9bf1fcd91346e2d7c76d2d37c0bd40a436f89f588078c19b1fd3ca6e7d','test':'62fdb167181390fe763ebf5f82f80eef7398424784592fbb47b1e45dc4e5e585'}
def held_out_subjects():
    split=PROJECT/'VIPL_fold'/'fold1.mat'
    return frozenset(int(x) for x in loadmat(split)['fold1'].ravel())
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for x in iter(lambda:f.read(2**20),b""):h.update(x)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
def json_object_hash(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def once_json(p,d):
    if not p.resolve().is_relative_to(ROOT) or p.parent.stat().st_uid!=os.getuid():
        raise ValueError("Cannot write outside isolated run")
    tmp=p.parent/(f".{p.name}.{os.getpid()}.partial")
    with tmp.open("x",encoding="utf-8") as f:
        json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False)
    try:
        if p.exists() and read(p)!=d:
            raise FileExistsError("Refusing to change immutable run provenance")
        if not p.exists():os.link(tmp,p)
    finally:
        tmp.unlink()

def reference():
    p=Path(os.environ['VIPL_TOOLBOX_PARENT']).expanduser().resolve()
    if p.resolve()!=p or p.stat().st_uid!=os.getuid():raise RuntimeError('Unexpected rPPG-Toolbox root')
    return p

def state(p):
    st=p.stat()
    return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]

@dataclass(frozen=True)
class Clip:
    domain:str
    recording:str
    video:Path
    wave:Path
    start:int
    hr:float


def _scan(part,seal=False):
    if ROOT.name!='fold1' or ROOT.stat().st_uid!=os.getuid():
        raise RuntimeError('Unexpected experiment directory')
    path=ROOT/'manifests'/(part+'.json')
    stamp=ROOT/'manifests'/(part+'_verified.json')
    if sha(path)!=PINS[part]:raise ValueError('Manifest checksum mismatch')
    doc=read(path)
    if doc['part']!=part or doc['domain']!='VIPL':raise ValueError('Unexpected split')
    expected=(86,1856,37816) if part=='train' else (21,467,9781)
    if not seal:prior=read(stamp)
    rows=[]
    subjects=set()
    seen=set()
    inventory={}
    HELD_OUT=held_out_subjects()
    for r in doc['records']:
        name=r['record']
        if not re.fullmatch(r'p[0-9]+/v[0-9]+(?:-[0-9]+)?/source[123]',name):raise ValueError(name)
        sid=int(name.split('/')[0][1:])
        if not 1<=sid<=107 or (sid in HELD_OUT)!=(part=='test') or (r['fold']==1)!=(part=='test'):
            raise ValueError('Fold contamination: '+name)
        subjects.add(sid)
        if name in seen:raise ValueError('Duplicate recording')
        seen.add(name)
        folder=PROJECT/'records/VIPL'/name
        v,w=folder/'rgb.npy',folder/'pulse.npy'
        for p in (v,w):
            if not p.is_file() or p.resolve()!=p or p.stat().st_uid!=os.getuid():
                raise ValueError('Missing or unexpected input: '+str(p))
            key=name+'/'+p.name
            inventory[key]=state(p)
            if seal:
                if sha(p)!=r['sha256'][p.stem]:raise ValueError('Asset SHA mismatch: '+key)
            elif prior['stats'].get(key)!=inventory[key]:raise ValueError('Asset changed: '+key)
        n=r['frames']
        if seal:
            video=np.load(v,allow_pickle=False,mmap_mode='r')
            wave=np.load(w,allow_pickle=False,mmap_mode='r')
            if video.shape!=(n,72,72,3) or video.dtype!=np.uint8 or wave.shape!=(n,) or wave.dtype!=np.float32 or not np.isfinite(wave).all():
                raise ValueError('Bad frame grid or reference: '+name)
        starts=set()
        for j,hr in r['windows']:
            if j in starts or j<0 or j%STRIDE or j+N>n or not math.isfinite(hr) or not 35<=hr<=220:
                raise ValueError('Invalid window: '+name)
            if seal and np.ptp(wave[j:j+N-1])<=1.e-7:raise ValueError('Flat pulse: '+name)
            starts.add(j)
            rows.append(Clip('VIPL',name,v,w,j,float(hr)))
        if seal and len(seen)%250==0: print('CHECK',part,len(seen),flush=True)
    if (len(subjects),len(seen),len(rows))!=expected:raise ValueError('Incomplete fold')
    if subjects!=(set(range(1,108))-HELD_OUT if part=='train' else HELD_OUT):raise ValueError('Incorrect subjects')
    proof={'part':part,'source_fingerprint':PINS[part],'folds':doc['folds'],'stats':inventory}
    if seal:once_json(stamp,proof)
    elif prior!=proof:raise ValueError('Host certification mismatch')
    result={'source_fingerprint':PINS[part],'part':part,'folds':doc['folds'],'subjects':len(subjects),
            'record_counts':{'VIPL':len(seen)},'obs_clip_count':len(rows),'clip_counts':{'VIPL':len(rows)},
            'source_order':list(ORDER),'target':TARGET,'observed_mean_bpm':sum(x.hr for x in rows)/len(rows),
            'asset_inventory_sha256':sha(stamp)}
    return rows,result

def inspect():
    return _scan('train')

class Windows(Dataset):
    def __init__(self,rows):
        self.rows=rows
        self.cache=OrderedDict()
    def __len__(self):return len(self.rows)
    def _load(self,p):
        if p not in self.cache:self.cache[p]=np.load(p,allow_pickle=False,mmap_mode="r")
        self.cache.move_to_end(p)
        if len(self.cache)>96:self.cache.popitem(last=False)
        return self.cache[p]
    def __getitem__(self,i):
        x=self.rows[i]
        v=np.array(self._load(x.video)[x.start:x.start+N],copy=True)
        w=np.array(self._load(x.wave)[x.start:x.start+N-1],copy=True)
        return torch.from_numpy(v).permute(3,0,1,2).contiguous(),torch.from_numpy(w),torch.tensor(x.hr,dtype=torch.float32)


if __name__=='__main__':
    import sys
    part=sys.argv[1]
    if part not in ('train','test'):raise ValueError('Invalid part')
    if part=='test' and not (ROOT/'runs/adapt/final/provenance.json').is_file():raise ValueError('Test only after FP completion')
    r,report=_scan(part,seal=True)
    ds=Windows(r)
    for i in [0,len(ds)//2,len(ds)-1]:
        v,w,hr=ds[i]
        assert v.shape==(3,160,72,72) and w.shape==(159,) and math.isfinite(float(hr))
    print('DATA_VERIFIED',json.dumps(report),flush=True)
