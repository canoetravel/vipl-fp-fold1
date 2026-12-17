"""Build the subject-exclusive VIPL Fold 1 manifests from the existing fixed RGB reconstruction."""
from pathlib import Path
import json, hashlib, re, os, math, struct
from scipy.io import loadmat
import numpy as np

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
SRC=Path(os.environ['VIPL_RECONSTRUCTION_ROOT']).expanduser().resolve()
DEFINITION=["95440ae66d2ceb67f1a9b2880e7b8efe2461742ff2902b1c88c7e99959b51d61","0d1227246f91c8e6e621a86716474cbe443ef5ea6957c23bad1130807b3b2794","0213ef97de1625ba6ba8250b6db2edbf3a3ccf3cac8df5ae93cc137d58a0b208","89b2b7c1e4b3bb41fb6d0e505a68ff98fd6017ad2cb5185cbd80ef98d2211e82","526fdd788a3899f8f2325ee7ef3eceaf8f60ef18879be5fe343f4a5d197f5e1c"]
def load_verified(p,expected):
    data=p.read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected:raise ValueError(p)
    return json.loads(data)
def put(name,doc):
    data=(json.dumps(doc,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode()
    p=ROOT/'manifests'/name
    if not p.exists():
        with p.open('xb') as f:f.write(data)
    if p.is_symlink() or p.read_bytes()!=data: raise ValueError('Manifest conflict: '+name)
    return hashlib.sha256(data).hexdigest()

def main():
    os.umask(0o077)
    assert ROOT.name=='fold1' and ROOT.stat().st_uid==os.getuid()
    (ROOT/'manifests').mkdir(exist_ok=True)
    which={}
    for i,digest in enumerate(DEFINITION,1):
        p=BASE/'VIPL_fold'/f'fold{i}.mat'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
        group=loadmat(p)[p.stem].reshape(-1).tolist()
        assert len(group)==[21,21,21,22,22][i-1]
        for x in group:
            assert x==int(x) and int(x) not in which
            which[int(x)]=i
    assert set(which)==set(range(1,108))
    digest='ddf38ea2e7fe3100b2ff24bdf57b4670bd429f2b87d121a1f4b65059ef43d333'
    full=load_verified(SRC/'full_receipt.json',digest)
    inventory=Path(os.environ['VIPL_CACHE_INVENTORY']).expanduser().resolve()
    fingerprints=load_verified(inventory,'ce561626bb34154503c62412dd1abd191da3f4da6b014bc39ea82ea05c65ab7b')['entries']
    data={'train':[],'test':[]}
    seen=set()
    records=set()
    counts=[0]*5
    for item in full['sources']:
        if item['domain']!='VIPL' or item['status']!='prepared':continue
        name=item['record']
        assert re.fullmatch(r'p[0-9]+/v[0-9]+(?:-[0-9]+)?/source[123]',name) and name not in records
        records.add(name)
        subject=name.split('/')[0]
        fold=which[int(subject[1:])]
        part='test' if fold==1 else 'train'
        frames=item['source']['n_grid_frames']
        fpsha={}
        for kind in ['rgb','pulse']:
            rel='VIPL/'+name+'/'+kind+'.npy'
            assert item[kind]=='records/'+rel
            fpsha[kind]=fingerprints[rel][0]
        assert item['pulse_sha']==fpsha['pulse']
        windows=[]
        for start,target in item['windows']:
            key=(name,start)
            hr=float(np.float32(target))
            assert key not in seen and start>=0 and start%36==0 and start+160<=frames and math.isfinite(hr) and 35<=hr<=220
            seen.add(key)
            counts[fold-1]+=1
            windows.append([start,hr])
        assert windows
        data[part].append(dict(record=name,subject=subject,fold=fold,frames=frames,sha256=fpsha,windows=windows))
    assert counts==[9781,9094,8954,9914,9854] and len(seen)==47597
    summary={'data':'VIPL-HR','heldout':1,'definitions_sha256':DEFINITION,'reconstruction_sha256':digest,'counts_by_fold':counts}
    for part,expected in [('train',(86,1856,37816)),('test',(21,467,9781))]:
        rows=data[part]
        subjects=sorted(set(x['subject'] for x in rows),key=lambda s:int(s[1:]))
        assert (len(subjects),len(rows),sum(len(x['windows']) for x in rows))==expected
        info=dict(part=part,subjects=subjects,folds=sorted(set(x['fold'] for x in rows)),record_count=expected[1],
                  window_count=expected[2],fps=30,frames=160,ppg=159,stride=36,hr_dtype='float32',domain='VIPL')
        sha=put(part+'.json',{**info,'records':rows})
        summary[part]={**info,'sha256':sha}
    assert not set(summary['train']['subjects']) & set(summary['test']['subjects'])
    summary['subject_intersection']=0
    summary['record_intersection']=0
    summary['window_intersection']=0
    out=put('split.json',summary)
    print(json.dumps({'split':out,'counts':counts,'train':summary['train']['sha256'],'test':summary['test']['sha256']}),flush=True)
if __name__=='__main__':main()
