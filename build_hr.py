"""Only training folds may contribute HR targets. Never drop/reorder clips."""
from pathlib import Path
import numpy as np, json,hashlib,h5py,csv
from scipy.signal import butter,filtfilt
from evaluation.post_process import _detrend,_calculate_fft_hr
from prepare import root
from verify_results import hr
b,a=butter(1,[.6/30*2,3.3/30*2],btype='bandpass')
train=[]
for r in json.loads(Path("manifest.json").read_text()):
    if r['fold']==1: continue
    with h5py.File(root/r['id']/'sample.hdf5','r') as f: y=f['ecg_data'][:]
    assert hashlib.sha256(y.tobytes()).hexdigest()==r['y_sha256']
    for s in r['starts']:
        w=y[s:s+160]
        value=float(_calculate_fft_hr(filtfilt(b,a,_detrend(w,100)),fs=30))
        assert np.isfinite(value) and 36<=value<=198 and hr(w)==value
        train.append([r['id'],s,value])
assert len(train)==10315 and len({(k,s) for k,s,h in train})==10315
with open('train_hr.csv','x') as f:
    out=csv.writer(f)
    out.writerow(['record','start','bpm'])
    out.writerows(train)
vals=np.array([v for _,_,v in train])
print(len(train),len(np.unique(vals)),np.percentile(vals,[0,25,50,75,100]),vals.mean())
