import official_windows
from pathlib import Path
import numpy as np
import csv,json
from evaluation.post_process import calculate_metric_per_video

def save_csv(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def join(parts,starts):
    assert sorted(parts)==starts
    windows=np.stack([parts[s].detach().cpu().numpy() for s in starts])
    assert windows.shape==(len(starts),160) and np.isfinite(windows).all()
    assert starts==list(range(0,len(starts)*160,160))
    wave=np.asarray(official_windows._reform_data_from_dict(parts))
    assert np.array_equal(wave,windows.flatten())
    return windows,wave

def metrics(pred,truth,records,out=None,notify=None):
    assert set(pred)==set(truth)==set(records)
    arrays={}
    rows=[]
    for i,(k,r) in enumerate(records.items(),1):
        starts=r['starts']
        pw,p=join(pred[k],starts)
        tw,t=join(truth[k],starts)
        assert 0<=r['n']-len(p)<160
        gt,est,_,_=calculate_metric_per_video(p,t,fs=30,diff_flag=False,use_bandpass=True,hr_method='FFT')
        assert np.isfinite(gt) and np.isfinite(est)
        rows.append(dict(record=k,subject=r['subject'],n_windows=len(starts),frames=len(p),hr_true=float(gt),
                         hr_pred=float(est),abs_error=float(abs(est-gt))))
        arrays[k.replace('/','_')]=np.stack([pw,tw])
        if notify and i%100==0: notify(i)
    if out:
        assert len(rows)==471 and sum(r['n_windows'] for r in rows)==2595
        out.mkdir(exist_ok=True)
        save_csv(out/'recordings.csv',rows)
        np.savez(out/'waves.npz',**arrays)
    t=np.array([r['hr_true'] for r in rows])
    p=np.array([r['hr_pred'] for r in rows])
    return dict(n_recordings=len(t),mae=float(np.mean(np.abs(t-p))),rmse=float(np.sqrt(np.mean((t-p)**2))),
                r=float(np.corrcoef(t,p)[0,1]) if len(p)>1 and t.std()>0 and p.std()>0 else None)
