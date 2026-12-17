"""Train and evaluate a fresh legacy-VIPL adaptation using a pinned external initializer."""
import argparse
from collections import OrderedDict, defaultdict
import fcntl
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import time

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from prepare import RAW, ROOT, SEED, N, checksum_tuple, read, sha, write

OLD = ROOT
sys.path.insert(0,str(OLD))
import fp_backend as cached
from gpu_gate import check

MAX_EPOCHS = 6
CANDIDATES = (2, 4, 6)
BATCH = 16
ACCUM = 2
PER_RECORD = 3
WORKERS = 4
CONFIG = dict(seed=SEED,epochs=MAX_EPOCHS,candidate_epochs=CANDIDATES,clip_size=[160,72,72,3],
              fs=30,loss='negative waveform Pearson + 0.01*(heart rate MSE + SmoothL1 beta 10)',
              label='legacy HDF5 waveform peak frequency per clip, fixed 36 to 198 BPM',
              precision='bf16 train, fp32 inference',init='PUB adapt epoch 200, no VIPL training',
              microbatch=BATCH,accum=ACCUM,train_windows_per_record_epoch=PER_RECORD,workers=WORKERS,
              rgb_resize='float 64 to 72, bilinear and /255',max_lr=1e-4,warmup_ratio=.1,weight_decay=1e-4,
              model='VITAL released FactorizePhys + FSAM + waveform HR head',
              gpu_policy='verified idle physical GPU 2 or 4')


class HRHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(159,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,1))

    def forward(self,x):
        return self.net(x).squeeze(-1)


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def init():
    p=read('init/provenance.json')
    assert p['source_order']==['PURE','UBFC','BUAA'] and p['heldout']=='VIPL'
    assert p['epoch']==200 and p['test_read'] is False and p['phase']=='adapt'
    for name in ('encoder.pt','hr_head.pt'):
        assert sha(ROOT/'init'/name)==p['exports'][name]['sha256']
    cfg=dict(cached.model_config,MD_FSAM=True,MD_RESIDUAL=True,MD_INFERENCE=True,frames=160)
    device=torch.device('cuda:0')
    enc=cached.FactorizePhys(frames=160,md_config=cfg,in_channels=3,dropout=.1,device=device).to(device)
    head=HRHead().to(device)
    for model,file in ((enc,'encoder.pt'),(head,'hr_head.pt')):
        model.load_state_dict(torch.load(ROOT/'init'/file,map_location='cpu',weights_only=True),strict=True)
    return enc,head


class LegacyWindows(Dataset):
    def __init__(self, records, epoch=None):
        self.rows=[]
        self.files=OrderedDict()
        self.ids=[x['record'] for x in records]
        order=list(range(len(records)))
        rng=random.Random(SEED+(epoch or 0))
        if epoch:
            rng.shuffle(order)
        for k in order:
            r=records[k]
            x=r['windows']
            if epoch and len(x)>PER_RECORD:
                x=[rng.choice(x[i*len(x)//PER_RECORD:(i+1)*len(x)//PER_RECORD])
                   for i in range(PER_RECORD)]
            self.rows.extend((r['record'],r['file_stat'],i,h,k,r['record_reference']) for i,h in x)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        label,sig,start,hr,k,ref=self.rows[i]
        if label not in self.files:
            f=RAW/label/'sample.hdf5'
            assert list(checksum_tuple(f))==sig, f
            self.files[label]=h5py.File(f,'r')
        self.files.move_to_end(label)
        if len(self.files)>6:
            self.files.popitem(last=False)[1].close()
        f=self.files[label]
        v=np.asarray(f['video_data'][:,start:start+N],dtype=np.float32)
        y=np.asarray(f['ecg_data'][start:start+N-1],dtype=np.float32)
        assert v.shape==(3,N,64,64) and y.shape==(N-1,) and np.isfinite(v).all() and np.isfinite(y).all()
        assert v.min()>=-1e-5 and v.max()<=255.0001
        return torch.from_numpy(v),torch.from_numpy(y),hr,k,ref if ref is not None else 0.,start


def loader(ds,batch=BATCH,workers=WORKERS):
    return DataLoader(ds,batch_size=batch,shuffle=False,pin_memory=True,num_workers=workers,
                      multiprocessing_context='spawn' if workers else None)


def prepare(v):
    v=v.to('cuda',non_blocking=True,dtype=torch.float32)
    b,c,t,_,_=v.shape
    frames=v.permute(0,2,1,3,4).reshape(b*t,c,64,64)
    frames=F.interpolate(frames,size=(72,72),mode='bilinear',align_corners=False)
    return frames.reshape(b,t,c,72,72).permute(0,2,1,3,4).contiguous().div_(255.)


def calc(enc,head,v,w,y):
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        p=enc(prepare(v))[0]
        h=head(p)
    p,h=p.float(),h.float()
    w=w.to('cuda',non_blocking=True)
    y=y.to('cuda',dtype=torch.float32,non_blocking=True)
    a=p-p.mean(dim=1,keepdim=True)
    b=w-w.mean(dim=1,keepdim=True)
    den=(a.square().sum(dim=1)*b.square().sum(dim=1)+1e-8).sqrt().clamp_min(1e-8)
    wave=(1-(a*b).sum(dim=1)/den).mean()
    hrloss=F.mse_loss(h,y)+F.smooth_l1_loss(h,y,beta=10.)
    return wave+.01*hrloss,wave,hrloss


def score(rows):
    a=[r['pred_hr'] for r in rows]
    b=[r['gt_hr'] for r in rows]
    e=[p-y for p,y in zip(a,b)]
    assert statistics.pstdev(a)>0 and statistics.pstdev(b)>0
    return dict(n=len(rows),mae=statistics.mean(map(abs,e)),rmse=math.sqrt(statistics.mean(x*x for x in e)),
                r=statistics.correlation(a,b),sd=statistics.pstdev(e))


@torch.inference_mode()
def evaluate(enc,head,records,label):
    enc.eval()
    head.eval()
    data=LegacyWindows(records)
    groups=defaultdict(list)
    raw=[]
    for v,w,y,k,ref,start in loader(data,6):
        output=head(enc(prepare(v))[0]).detach().cpu().tolist()
        for j,h,rf,st in zip(k.tolist(),output,ref.tolist(),start.tolist()):
            assert math.isfinite(h)
            video=data.ids[j]
            assert rf==records[j]['record_reference']
            groups[video].append(h)
            raw.append(dict(record=video,start=st,pred_hr=h))
    assert len(raw)==len(data) and len(groups)==len(records)
    assert len({(r['record'],r['start']) for r in raw})==len(data)
    videos=[dict(record=r['record'],gt_hr=r['record_reference'],pred_hr=statistics.mean(groups[r['record']]),
                 windows=len(groups[r['record']])) for r in records]
    result=score(videos)
    write(label+'.json', dict(metrics=result,videos=videos,windows=raw,
                              phase=label,precision='fp32',batch_size=6))
    print('VIDEO',label,json.dumps(result),flush=True)
    return result


def save_state(path,enc,head,opt,sched,epoch):
    p=ROOT/path
    temp=p.with_name('.'+p.name+f'.{os.getpid()}')
    torch.save(dict(encoder=enc.state_dict(),head=head.state_dict(),
                    optim=opt.state_dict(),sched=sched.state_dict(),epoch=epoch),temp)
    os.replace(temp,p)


def restore(path,enc,head,opt=None,sched=None):
    d=torch.load(ROOT/path,map_location='cpu',weights_only=True)
    enc.load_state_dict(d['encoder'],strict=True)
    head.load_state_dict(d['head'],strict=True)
    if opt is not None:
        opt.load_state_dict(d['optim'])
        sched.load_state_dict(d['sched'])
    return d['epoch']


def preview(enc,head,records,val):
    enc.train()
    head.train()
    ds=LegacyWindows(records[:12],1)
    for i,(v,w,y,*_) in enumerate(loader(ds,BATCH,0)):
        seed(SEED+i)
        z,_,_=calc(enc,head,v,w,y)
        g=torch.autograd.grad(z,tuple(enc.parameters())+tuple(head.parameters()),allow_unused=True)
        assert torch.isfinite(z) and any(x is not None and float(x.detach().norm())>0 for x in g)
        if i==1:
            break
    enc.eval()
    head.eval()
    with torch.inference_mode():
        v,_,_,*_=next(iter(loader(LegacyWindows(val[:2]),6,0)))
        y=head(enc(prepare(v))[0])
        assert y.shape==(len(v),) and torch.isfinite(y).all()
    print('GPU_PROBE_OK',torch.cuda.get_device_name(),torch.cuda.max_memory_reserved(),flush=True)


def training(phase,records,last,val=None):
    enc,head=init()
    params=list(enc.parameters())+list(head.parameters())
    size=len(LegacyWindows(records,1))
    steps=math.ceil(size/(BATCH*ACCUM))
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=1e-4,epochs=MAX_EPOCHS,steps_per_epoch=steps,pct_start=.1)
    existing=sorted(ROOT.glob(f'{phase}_epoch_*.pt'))
    start=restore(existing[-1].name,enc,head,opt,sched)+1 if existing else 1
    if val is not None and not (ROOT/'validation_000.json').exists():
        evaluate(enc,head,val,'validation_000')
    if start>1 and val is not None and start-1 in CANDIDATES and not (ROOT/f'validation_{start-1:03d}.json').exists():
        evaluate(enc,head,val,f'validation_{start-1:03d}')
    for e in range(start,last+1):
        seed(SEED+e)
        enc.train()
        head.train()
        ds=LegacyWindows(records,e)
        assert len(ds)==size
        opt.zero_grad(set_to_none=True)
        recorded=[]
        now=time.monotonic()
        for j,(v,w,y,*_) in enumerate(loader(ds)):
            z,wl,hl=calc(enc,head,v,w,y)
            if not torch.isfinite(z):
                raise RuntimeError('Non-finite training loss')
            group_size=min(BATCH*ACCUM,len(ds)-(j//ACCUM)*(ACCUM*BATCH))
            (z*(len(v)/group_size)).backward()
            recorded.append((float(z.detach()),float(wl.detach()),float(hl.detach()),len(v)))
            if (j+1)%ACCUM==0 or (j+1)*BATCH>=len(ds):
                torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if j%60==0:
                print('STEP',phase,e,j+1,'of',math.ceil(size/BATCH),round(time.monotonic()-now,2),flush=True)
        assert sum(x[3] for x in recorded)==size
        losses=[sum(row[k]*row[3] for row in recorded)/size for k in range(3)]
        result=dict(phase=phase,epoch=e,windows=size,loss=losses[0],wave_loss=losses[1],hr_loss=losses[2],
                    seconds=time.monotonic()-now,steps=steps,lr=float(opt.param_groups[0]['lr']))
        save_state(f'{phase}_epoch_{e:03d}.pt',enc,head,opt,sched,e)
        write(f'{phase}_epoch_{e:03d}.json',result)
        print('TRAIN_EPOCH',json.dumps(result),flush=True)
        if val is not None and e in CANDIDATES:
            evaluate(enc,head,val,f'validation_{e:03d}')
    return enc,head,opt,sched


def publish_weight(name,state):
    tmp=ROOT/f'.{name}.{os.getpid()}'
    torch.save({k:v.detach().cpu() for k,v in state.items()},tmp)
    os.replace(tmp,ROOT/name)


def pipeline():
    for part in ('train','val'):
        for _ in range(180):
            if (ROOT/(part+'_manifest.json')).is_file():
                break
            time.sleep(2)
        else:
            raise RuntimeError(f'{part} manifest missing; inspect prepare.log')
    train=read('train_manifest.json')['recordings']
    val=read('val_manifest.json')['recordings']
    assert len(train)+len(val)==1904 and {r['subject'] for r in train}.isdisjoint({r['subject'] for r in val})
    assert all(r['official_fold'] in (2,3,4,5) for r in train+val)
    cfg=dict(CONFIG,train_sha=sha(ROOT/'train_manifest.json'),val_sha=sha(ROOT/'val_manifest.json'),
             train_implementation_sha=sha(ROOT/'train.py'),prepare_implementation_sha=sha(ROOT/'prepare.py'),
             init_provenance_sha=sha(ROOT/'init/provenance.json'),host='160')
    if (ROOT/'config.json').exists():
        assert read('config.json')==json.loads(json.dumps(cfg))
    else:
        write('config.json',cfg)
    if not (ROOT/'pilot_ok.json').exists():
        enc,head=init()
        preview(enc,head,train,val)
        write('pilot_ok.json',dict(passed=True,gpu=torch.cuda.get_device_name(),peak_bytes=torch.cuda.max_memory_reserved(),
                                   gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES']))
        del enc,head
    if not (ROOT/'selection.json').is_file():
        training('development',train,MAX_EPOCHS,val)
        measures={str(e):read(f'validation_{e:03d}.json')['metrics'] for e in CANDIDATES}
        selected=min(CANDIDATES,key=lambda e: (measures[str(e)]['mae'],e))
        baseline=read('validation_000.json')['metrics']
        choice=dict(epoch=selected,validation=measures,initial_validation=baseline,rule='lowest validation recording MAE, ties use earlier epoch')
        write('selection.json',choice)
        print('SELECTION',json.dumps(choice),flush=True)
    selected=read('selection.json')['epoch']
    if not (ROOT/'final_provenance.json').is_file():
        enc,head,opt,sched=training('refit',sorted(train+val,key=lambda r:r['record']),selected)
        save_state('final.pt',enc,head,opt,sched,selected)
        publish_weight('encoder.pt',enc.state_dict())
        publish_weight('hr_head.pt',head.state_dict())
        report=dict(phase='final',epoch=selected,train_subjects=86,heldout='VIPL Fold 1',
                    checkpoint_sha256=sha(ROOT/'final.pt'),encoder_sha256=sha(ROOT/'encoder.pt'),
                    hr_head_sha256=sha(ROOT/'hr_head.pt'),config_sha256=sha(ROOT/'config.json'),
                    selection_sha256=sha(ROOT/'selection.json'),fold1_seen_during_training_or_selection=False)
        write('final_provenance.json',report)
    if not (ROOT/'test_result.json').exists():
        subprocess.run([sys.executable,'-Bu',str(ROOT/'prepare.py'),'test'],check=True,cwd=ROOT)
        a=read('final_provenance.json')
        assert sha(ROOT/'final.pt')==a['checkpoint_sha256'] and selected==a['epoch']
        test=read('test_manifest.json')['recordings']
        assert len(test)==467 and {r['official_fold'] for r in test}=={1}
        enc,head=init()
        restore('final.pt',enc,head)
        evaluate(enc,head,test,'test_result')
        write('test_receipt.json',dict(result_sha256=sha(ROOT/'test_result.json'),manifest_sha256=sha(ROOT/'test_manifest.json'),
                                       provenance_sha256=sha(ROOT/'final_provenance.json'),completed=True))
    print('LEGACY_FP_DONE',json.dumps(read('test_result.json')['metrics']),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',type=int)
    a=p.parse_args()
    if a.device is not None:
        selected=check(a.device)
        if not selected or selected['gpu_uuid']!=os.environ['CUDA_VISIBLE_DEVICES']:
            sys.exit(75)
        assert a.device in (2,4) and torch.cuda.device_count()==1
        assert torch.cuda.is_bf16_supported()
        torch.set_num_threads(1)
        torch.cuda.reset_peak_memory_stats()
        pipeline()
        return
    assert not any(shutil.which(q) for q in ('squeue','qstat','bjobs'))
    with (ROOT/'training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for idx in (2,4):
                g=check(idx)
                if not g:
                    continue
                for _ in range(3):
                    time.sleep(1)
                    if not check(idx,g):
                        break
                else:
                    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=g['gpu_uuid'],
                             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',USE_TF='0')
                    print('VERIFIED_GPU',idx,g['gpu_uuid'],flush=True)
                    ret=subprocess.call([sys.executable,'-Bu',str(ROOT/'train.py'),'--device',str(idx)],env=env)
                    if ret!=75:
                        sys.exit(ret)
            print('WAITING_AVAILABLE_GPU',flush=True)
            time.sleep(30)


if __name__=='__main__':
    main()
