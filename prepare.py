from official_windows import chunk
from pathlib import Path
from scipy.io import loadmat
import h5py, numpy as np, json, collections, hashlib
import os
root=Path(os.environ['VIPL_ROOT']).expanduser().resolve()
def build():
    folds={}
    records=[]
    missing=[]
    for i in range(1,6):
        key=f'fold{i}'
        for p in loadmat(root/'VIPL_fold'/(key+'.mat'))[key].flatten().tolist():
            assert p not in folds
            folds[int(p)]=i
    assert set(folds)==set(range(1,108))
    for p,i in sorted(folds.items()):
        for v in sorted((root/f'p{p}').glob('v*/source[123]')):
            if not (v/'video.avi').is_file(): continue
            k=str(v.relative_to(root))
            if not (v/'sample.hdf5').is_file():
                missing.append(k)
                continue
            with h5py.File(v/'sample.hdf5','r') as f:
                y=f['ecg_data'][:]
                n=len(y)
                x=f['video_data']
                assert x.shape==(3,n,64,64) and x.dtype==y.dtype==np.float32
                assert y.shape==(n,) and np.isfinite(y).all() and n>=160
                assert (np.lib.stride_tricks.sliding_window_view(y,160)[::160].std(axis=1)>1e-7).all()
                rate=(v/'rate.txt').read_text().splitlines()
                assert int(float(rate[1].split(':')[-1])*30/float(rate[0].split(':')[-1]))==n
                frame_ids=np.arange(n)
                clips,refs=chunk(None,frame_ids,y,160)
                assert clips.shape==(n//160,160)
                assert np.array_equal(clips.flatten(),frame_ids[:160*(n//160)])
                assert np.array_equal(refs.flatten(),y[:160*(n//160)])
                assert list(clips[:,0])==list(range(0,n-159,160))
                records.append(dict(id=k,subject=p,fold=i,n=n,starts=clips[:,0].tolist(),
                                    y_sha256=hashlib.sha256(y.tobytes()).hexdigest()))
    assert len(missing)==3
    assert len({r['id'] for r in records})==len(records)==2375
    for test,expected in [(False,(86,1904,10315)),(True,(21,471,2595))]:
        rows=[r for r in records if (r['fold']==1)==test]
        stats=(len({r['subject'] for r in rows}),len(rows),sum(len(r['starts']) for r in rows))
        assert stats==expected
        print('test' if test else 'train',stats)
    print('Missing caches:',len(missing))
    Path('manifest.tmp').write_text(json.dumps(records,sort_keys=True,indent=1))
    Path('manifest.tmp').replace('manifest.json')
if __name__=='__main__': build()
