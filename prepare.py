"""Build isolated VIPL legacy manifests. Author MAT files determine participant membership."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parent
RAW = Path(os.environ['VIPL_RAW_ROOT'])
SEED = 42
N = 160
TRAIN_STRIDE = 80
EVAL_STRIDE = 80
FOLDS_SHA = (
    '95440ae66d2ceb67f1a9b2880e7b8efe2461742ff2902b1c88c7e99959b51d61',
    '0d1227246f91c8e6e621a86716474cbe443ef5ea6957c23bad1130807b3b2794',
    '0213ef97de1625ba6ba8250b6db2edbf3a3ccf3cac8df5ae93cc137d58a0b208',
    '89b2b7c1e4b3bb41fb6d0e505a68ff98fd6017ad2cb5185cbd80ef98d2211e82',
    '526fdd788a3899f8f2325ee7ef3eceaf8f60ef18879be5fe343f4a5d197f5e1c',
)
REF_SHA = os.getenv('VIPL_REFERENCE_SHA256')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()


def read(name):
    return json.loads((ROOT / name).read_bytes())


def write(name, x):
    f = ROOT / name
    tmp = f.with_name('.'+f.name+f'.{os.getpid()}')
    with tmp.open('x') as h:
        json.dump(x, h, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, f)


def folds():
    assigned = {}
    val = set()
    rng = random.Random(SEED)
    for i, seal in enumerate(FOLDS_SHA, 1):
        p = RAW/'VIPL_fold'/f'fold{i}.mat'
        assert sha(p) == seal
        people = sorted(int(x) for x in loadmat(p)[f'fold{i}'].ravel())
        assert len(people) == (21 if i < 4 else 22)
        assert not assigned.keys() & set(people)
        assigned.update({p:i for p in people})
        if i > 1:
            val.update(rng.sample(people, 3))
    assert set(assigned) == set(range(1,108)) and len(val)==12
    return assigned, val


def checksum_tuple(path):
    v = path.stat()
    return v.st_size, v.st_mtime_ns


SOS = butter(1, (.6, 3.3), btype='bandpass', fs=30, output='sos')
NFFT = 1024
FREQ = np.fft.rfftfreq(NFFT, 1/30) * 60
KEEP = (FREQ >= 36) & (FREQ <= 198)
HANN = np.hanning(N - 1)


def hr_windows(w, stride):
    starts = list(range(0, len(w)-N+1, stride))
    if starts and starts[-1] != len(w)-N:
        starts.append(len(w)-N)
    if not starts:
        return []
    w = np.lib.stride_tricks.sliding_window_view(w, N-1)[starts].astype(np.float64)
    valid = np.isfinite(w).all(axis=1) & (np.nanstd(w,axis=1)>1e-7)
    w = w[valid]
    if not len(w):
        return []
    z = sosfiltfilt(SOS, w, axis=1)
    powers = abs(np.fft.rfft((z-z.mean(axis=1,keepdims=True))*HANN, n=NFFT, axis=1))**2
    bpm = FREQ[KEEP][powers[:,KEEP].argmax(axis=1)]
    assert np.isfinite(bpm).all() and np.all((bpm>=36)&(bpm<=198))
    return [[int(i),float(h)] for i,h in zip(np.array(starts)[valid], bpm)]


def describe(path, part, assigned, refs):
    rec = '/'.join(path.relative_to(RAW).parts[:-1])
    subject = int(rec.split('/')[0][1:])
    f = assigned[subject]
    assert (f==1) == (part=='test')
    assert path.resolve()==path and path.is_relative_to(RAW)
    with h5py.File(path,'r') as x:
        v = x['video_data']
        w = np.asarray(x['ecg_data']).reshape(-1)
        n = v.shape[1]
        assert v.shape == (3,n,64,64) and v.dtype==np.float32 and w.shape == (n,) and n>=N
        p = v[:,::100,::8,::8]
        assert np.isfinite(p).all() and p.min()>=-1.e-5 and p.max()<=255.0001
    windows = hr_windows(w, TRAIN_STRIDE if part=='train' else EVAL_STRIDE)
    if not windows:
        raise ValueError(f'No usable legacy PPG windows for {rec}')
    ref_path = path.with_name('gt_HR.csv')
    if part=='test':
        ref = refs[rec]
        assert sha(ref_path)==ref['source_file_sha256']
        target = ref['reference']
    elif part=='val':
        h = np.loadtxt(ref_path,delimiter=',',skiprows=1).ravel()
        ok = h[np.isfinite(h) & (h>=35) & (h<=220)]
        assert len(ok)>0
        target = float(ok.mean())
    else:
        target = None
    return dict(record=rec, subject=subject, official_fold=f, file_stat=checksum_tuple(path),
                frames=n, windows=windows, record_reference=target)


def preflight():
    a = read('timing_probe.json')
    assert set(a) == {'source1','source2','source3'}
    for cam, rows in a.items():
        assert len(rows)==25
        assert min(x['endpoint_corr'] for x in rows)>.98 and max(x['peak_gap'] for x in rows)<1.
        assert all(29.5<=x['fps_camera']<=30.5 and x['pixels']=='float32' for x in rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('part',choices=('train','test'))
    part=parser.parse_args().part
    preflight()
    assigned,val = folds()
    sets = {'test':[], 'val':[], 'train':[]}
    if part=='test':
        final = read('final_provenance.json')
        assert final['phase']=='final' and final['checkpoint_sha256']==sha(ROOT/'final.pt')
        if REF_SHA:
            assert sha(ROOT/'official_reference.json')==REF_SHA
        doc=read('official_reference.json')
        refs=doc['references']
        paths=[RAW/rec/'sample.hdf5' for rec in sorted(refs)]
        assert len(paths)==467
    else:
        refs={}
        paths=[]
        for p,f in sorted(assigned.items()):
            if f!=1:
                paths.extend(sorted((RAW/f'p{p}').glob('v*/source[123]/sample.hdf5')))
        assert len(paths)==1904
    for k,p in enumerate(paths,1):
        subject=int(p.relative_to(RAW).parts[0][1:])
        section='test' if part=='test' else ('val' if subject in val else 'train')
        sets[section].append(describe(p, section, assigned, refs))
        if k%400==0:
            print('manifest scan',part,k,flush=True)
    wanted=('test',) if part=='test' else ('train','val')
    for section in wanted:
        a=sets[section]
        observed={r['subject'] for r in a}
        expected = {p for p,f in assigned.items() if f==1} if section=='test' else (
            val if section=='val' else {p for p,f in assigned.items() if f!=1}-val)
        assert observed==expected
        assert len({r['record'] for r in a})==len(a)
        out=dict(split=section,recordings=a,subject_count=len(expected),fps=30,frames=N,
                 waveform_frames=N-1,seed=SEED,timing_probe_sha256=sha(ROOT/'timing_probe.json'))
        write(f'{section}_manifest.json',out)
        print('MANIFEST_READY',section,len(observed),len(a),sum(len(r['windows']) for r in a),
              sha(ROOT/f'{section}_manifest.json'),flush=True)


if __name__=='__main__':
    main()
