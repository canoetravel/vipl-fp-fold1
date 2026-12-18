"""Same HR path as calculate_metric_per_video(diff_flag=False,fs=30).
Memoize the deterministic linear detrend operator by length and skip unused SNR/MACC.
"""
from functools import lru_cache
import numpy as np
from scipy.signal import butter,filtfilt
from evaluation.post_process import _detrend,_calculate_fft_hr

@lru_cache(maxsize=12)
def detrending_matrix(n):
    return _detrend(np.eye(n),100)
b,a=butter(1,[.6/30*2,3.3/30*2],btype='bandpass')
def bpm(z):
    assert z.ndim==1 and np.isfinite(z).all()
    return float(_calculate_fft_hr(filtfilt(b,a,detrending_matrix(len(z))@z),fs=30))

if __name__=='__main__':
    import csv,sys
    from pathlib import Path
    base=Path(sys.argv[1])
    count=0
    for epoch in range(1,31):
        folder=base/f'evaluation_out/epoch_{epoch:02d}'
        rows=list(csv.DictReader((folder/'recordings.csv').open()))
        assert len(rows)==471
        with np.load(folder/'waves.npz') as store:
            for row in rows:
                p,t=store[row['record'].replace('/','_')]
                assert bpm(p.flatten())==float(row['hr_pred'])
                assert bpm(t.flatten())==float(row['hr_true'])
                count+=1
    print('FFT parity: all predicted and reference rates identical',count,detrending_matrix.cache_info())
