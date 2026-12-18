"""Independent CPU re-score of each saved epoch. Does not change any training state."""
import csv, json, hashlib
from pathlib import Path
import numpy as np, scipy.signal as signal
from scipy.sparse import diags,eye
from scipy.sparse.linalg import spsolve
from scipy.stats import pearsonr
import torch
import h5py
from prepare import root

def hr(win):
    x=win.astype(np.float64)
    y=x.flatten()
    n=len(y)
    d=diags([1,-2,1],[0,1,2],shape=(n-2,n),format='csc')
    y-=spsolve(eye(n,format='csc')+10000*(d.T@d),y)
    y=signal.filtfilt(*signal.butter(1,[.6,3.3],btype='bandpass',fs=30),y)
    bins=2**int(np.ceil(np.log2(n)))
    f=np.fft.rfftfreq(bins,1/30)
    power=np.abs(np.fft.rfft(y,n=bins))**2
    power[(f<.6)|(f>3.3)]=0
    return f[power.argmax()]*60

def check():
    recs=[r for r in json.loads(Path('manifest.json').read_text()) if r['fold']==1]
    names=[r['id'] for r in recs]
    assert len(names)==len(set(names))==471
    truth=[]
    for r in recs:
        with h5py.File(root/r['id']/'sample.hdf5','r') as f:
            y=f['ecg_data'][:]
        y=(y-y.mean())/y.std()
        truth.extend(np.lib.stride_tricks.sliding_window_view(y,160)[::160])
    assert len(truth)==2595
    normalized=[]
    for j in range(0,len(truth),4):
        q=np.asarray(truth[j:j+4],dtype=np.float64)
        normalized.extend((q-q.mean())/q.std(ddof=1))
    tmp=Path("trend.csv")
    rows=list(csv.DictReader(tmp.open()))
    for e,row in enumerate(rows,1):
        assert int(row['epoch'])==e
        ck=Path(f'checkpoints/epoch_{e:03d}.pt')
        cp=torch.load(ck,map_location='cpu',weights_only=False)
        assert cp['epoch']==e and cp['scheduler']['last_epoch']==e*2579
        assert cp['settings']['init']=='random' and all(torch.isfinite(v).all() for v in cp['model'].values())
        path=Path(f'evaluation_out/epoch_{e:03d}')
        values=list(csv.DictReader((path/'recordings.csv').open()))
        assert [r['record'] for r in values]==names
        offset=0
        with np.load(path/'waves.npz') as waves:
            assert len(waves.files)==471
            for r in values:
                a,b=waves[r['record'].replace('/','_')]
                n=int(r['n_windows'])
                assert a.shape==b.shape==(n,160) and np.isfinite(a).all()
                np.testing.assert_allclose(b,normalized[offset:offset+n],rtol=1e-5,atol=1e-5)
                offset+=n
                assert hr(a)==float(r['hr_pred']) and hr(b)==float(r['hr_true']),r
        assert offset==2595
        a,b=np.array([(float(v['hr_pred']),float(v['hr_true'])) for v in values]).T
        m=[sum(abs(a-b))/len(a),np.linalg.norm(a-b)/np.sqrt(len(a)),pearsonr(a,b).statistic]
        assert np.allclose(m,[float(row[x]) for x in ['mae','rmse','r']],rtol=0,atol=1e-10)
        print('verified',e,len(a),offset,m,hashlib.sha256(ck.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__': check()
