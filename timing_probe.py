import csv,json,re,os
from collections import defaultdict
from pathlib import Path
import h5py,numpy as np
from scipy.io import loadmat
from scipy.signal import butter,sosfiltfilt,fftconvolve
R=Path(os.environ['VIPL_RAW_ROOT'])
P=Path(os.environ['VIPL_RECONSTRUCTION_ROOT'])
X=json.load(open(P/'full_receipt.json'))
F={int(k):f for f in range(1,6) for k in loadmat(R/'VIPL_fold'/f'fold{f}.mat')[f'fold{f}'].ravel()}
A=defaultdict(list)
for a in X['sources']:
 if a['domain']=='VIPL' and 'source' in a and F[int(a['record'].split('/')[0][1:])]!=1 and (R/a['record']/'sample.hdf5').is_file():
  A[a['record'].split('/')[-1]].append(a)
def corr(x,y):
 return float(np.corrcoef(x,y)[0,1]) if np.std(x)>0 and np.std(y)>0 else 0
def summary(x):
 return [round(float(q),3) for q in np.quantile(x,[0,.1,.5,.9,1])]
out={}
for cam,rows in A.items():
 info=[]
 for j in np.linspace(0,len(rows)-1,25,dtype=int):
  a=rows[j];u=a['source'];base=R/a['record']
  with h5py.File(base/'sample.hdf5','r') as h:
   v=h['video_data']; y=np.asarray(h['ecg_data']).ravel()
   n=v.shape[1]; dt=str(v.dtype); pix=v[:,::35,::8,::8]
   assert n==len(y) and v.shape== (3,n,64,64)
  w=np.loadtxt(base/'wave.csv',delimiter=',',skiprows=1).ravel()
  assert len(w)==u['n_contact_samples'] and np.isfinite(w).all() and np.isfinite(y).all()
  x1=np.interp(np.linspace(0,len(w)-1,n),np.arange(len(w)),w)
  x2=np.interp(2*np.arange(n),np.arange(len(w)),w)
  # Use the same cardiac-band filter when comparing time axes.
  filt=butter(2,[.6,3.3],fs=30,btype='bandpass',output='sos')
  z=sosfiltfilt(filt,y);p=sosfiltfilt(filt,x1);t=sosfiltfilt(filt,x2)
  s=lambda x:np.abs(np.fft.rfft((x-x.mean())*np.hanning(n),n=4096))[85:451].argmax()+85
  diff=abs(s(z)-s(p))*1800/4096
  info.append(dict(record=a['record'],n=n,container_frames=u['n_raw_frames'],pixels=dt,min=float(pix.min()),max=float(pix.max()),fps_camera=(n-1)/u['camera_span_s'],fps_sensor=(n-1)/u['raw_sensor_span_s'],endpoint_corr=corr(z,p),nominal_corr=corr(z,t),peak_gap=diff))
 out[cam]=info
 print(cam,'counts',len(info),'fps_camera',summary([a['fps_camera'] for a in info]),'fps_sensor',summary([a['fps_sensor'] for a in info]),'corr_endpoint',summary([a['endpoint_corr'] for a in info]),'peak gap',summary([a['peak_gap'] for a in info]),'ranges',sorted({(a['pixels'],a['min'],a['max']) for a in info})[:10],flush=True)
Path('timing_probe.json').write_text(json.dumps(out,indent=2)+'\n')
