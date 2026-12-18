import json, hashlib
from pathlib import Path
import torch, numpy as np, h5py
from torch.utils.data import Dataset,DataLoader
from prepare import root

class VIPL(Dataset):
    def __init__(self,test=False):
        self.records={r['id']:r for r in json.loads(Path('manifest.json').read_text()) if (r['fold']==1)==test}
        self.items=[(k,s) for k,r in self.records.items() for s in r['starts']]
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        k,s=self.items[i]
        with h5py.File(root/k/'sample.hdf5','r') as h:
            x=h['video_data'][:,s:s+160]
            y=h['ecg_data'][:]
        assert hashlib.sha256(y.tobytes()).hexdigest()==self.records[k]['y_sha256']
        y=y-np.mean(y)
        y=y/np.std(y)
        assert x.shape==(3,160,64,64) and np.isfinite(x).all()
        return torch.from_numpy(x),torch.from_numpy(y[s:s+160]),k,s

class Batches:
    def __init__(self,ds,shuffle,g,workers):
        self.loader=DataLoader(ds,batch_size=4,shuffle=shuffle,num_workers=workers,pin_memory=True,
                               generator=g,drop_last=False)
    def __len__(self): return len(self.loader)
    def __iter__(self):
        for x,y,keys,starts in self.loader:
            b=len(x)
            x=x.to('cuda:0',non_blocking=True)
            x=torch.nn.functional.interpolate(x.view(-1,1,64,64),size=(72,72),mode='bilinear',align_corners=False)
            yield x.view(b,3,160,72,72),y,keys,starts
