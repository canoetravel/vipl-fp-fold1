"""Train 200 legacy-VIPL FP epochs, validate every sealed checkpoint, then test the selected one."""
import argparse
import csv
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

import numpy as np
import torch

import train as base
from prepare import ROOT, SEED, read, sha, write

EPOCHS=200
RUNS=ROOT/'epochs'
TRAIN_SHA=sha(ROOT/'train_manifest.json')
VAL_SHA=sha(ROOT/'val_manifest.json')


def epoch_dir(epoch):
    return RUNS/f'epoch_{epoch:03d}'


def sync(path):
    fd=os.open(path,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check_manifest():
    assert sha(ROOT/'train_manifest.json')==TRAIN_SHA
    assert sha(ROOT/'val_manifest.json')==VAL_SHA
    a=read('train_manifest.json')
    b=read('val_manifest.json')
    train=a['recordings']
    val=b['recordings']
    t={x['subject'] for x in train}
    v={x['subject'] for x in val}
    assert (len(t),len(v),len(train),len(val))==(74,12,1639,265)
    assert not t&v
    assert all(x['official_fold'] in (2,3,4,5) for x in train+val)
    assert a['split']=='train' and b['split']=='val'
    assert a['fps']==b['fps']==30 and a['frames']==b['frames']==160
    assert a['timing_probe_sha256']==b['timing_probe_sha256']==sha(ROOT/'timing_probe.json')
    cfg=dict(base.CONFIG,
        epochs=EPOCHS,candidate_epochs=list(range(1,EPOCHS+1)),train_subjects=74,validation_subjects=12,
        train_manifest_sha256=TRAIN_SHA,validation_manifest_sha256=VAL_SHA,
        comparison_rule='Every saved epoch, lowest unrounded validation recording MAE, earliest tie',
        fold1_rule='test one selected checkpoint after 200 validated epochs, no refit',
        initialization_sha256=sha(ROOT/'init/provenance.json'),
        trainer_sha256=sha(Path(__file__)),short_trainer_sha256=sha(ROOT/'train.py'),
        data_preparer_sha256=sha(ROOT/'prepare.py'),validation_precision='fp32, batch size 6',
        stored_state='encoder, HR head, AdamW, OneCycleLR, Python/NumPy/PyTorch CPU/CUDA RNG',
        host='160')
    if (ROOT/'long_config.json').exists():
        assert read('long_config.json')==json.loads(json.dumps(cfg))
    else:
        write('long_config.json',cfg)
    return train,val


def full_state(enc,head,opt,sched,epoch):
    name,keys,pos,gauss,spare=np.random.get_state()
    return dict(epoch=epoch,encoder=enc.state_dict(),head=head.state_dict(),optim=opt.state_dict(),
                sched=sched.state_dict(),python_rng=random.getstate(),
                numpy_rng=(name,keys.tolist(),pos,gauss,spare),
                torch_cpu_rng=torch.get_rng_state(),torch_cuda_rng=torch.cuda.get_rng_state(0))


def save_epoch(enc,head,opt,sched,result):
    e=result['epoch']
    target=epoch_dir(e)
    assert not target.exists()
    temp=RUNS/f'.epoch_{e:03d}.{os.getpid()}.{time.time_ns()}'
    temp.mkdir(mode=0o700)
    state=temp/'full_state.pt'
    torch.save(full_state(enc,head,opt,sched,e),state)
    sync(state)
    metrics=temp/'train_metrics.json'
    metrics.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    sync(metrics)
    digest=sha(state)
    record=dict(epoch=e,full_state_sha256=digest,train_metrics_sha256=sha(metrics),
                train_manifest_sha256=TRAIN_SHA,config_sha256=sha(ROOT/'long_config.json'),
                bytes=state.stat().st_size)
    commit=temp/'commit.json'
    commit.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    sync(commit)
    sync(temp)
    os.replace(temp,target)
    sync(RUNS)
    print('CHECKPOINT',e,digest,flush=True)


def commit(epoch):
    d=epoch_dir(epoch)
    x=read(str(d/'commit.json'))
    assert x['epoch']==epoch and x['train_manifest_sha256']==TRAIN_SHA
    assert x['config_sha256']==sha(ROOT/'long_config.json')
    assert x['full_state_sha256']==sha(d/'full_state.pt')
    assert x['train_metrics_sha256']==sha(d/'train_metrics.json')
    assert x['bytes']==(d/'full_state.pt').stat().st_size
    return x


def load_epoch(epoch,enc,head,opt=None,sched=None):
    c=commit(epoch)
    state=torch.load(epoch_dir(epoch)/'full_state.pt',map_location='cpu',weights_only=True)
    expected={'encoder','head','optim','sched','epoch','python_rng','numpy_rng','torch_cpu_rng','torch_cuda_rng'}
    assert set(state)==expected and state['epoch']==epoch
    enc.load_state_dict(state['encoder'],strict=True)
    head.load_state_dict(state['head'],strict=True)
    if opt is not None:
        opt.load_state_dict(state['optim'])
        sched.load_state_dict(state['sched'])
        assert sched.last_epoch==read(str(epoch_dir(epoch)/'train_metrics.json'))['updates_total']
        random.setstate(state['python_rng'])
        name,keys,pos,gauss,spare=state['numpy_rng']
        np.random.set_state((name,np.asarray(keys,dtype=np.uint32),pos,gauss,spare))
        torch.set_rng_state(state['torch_cpu_rng'])
        torch.cuda.set_rng_state(state['torch_cuda_rng'],device=0)
    return c


def recalc(path,records):
    obj=read(str(path))
    wanted={r['record']:(r['record_reference'],{x[0] for x in r['windows']}) for r in records}
    groups={k:{} for k in wanted}
    for w in obj['windows']:
        label=w['record']
        k=w['start']
        assert k in wanted[label][1] and k not in groups[label] and math.isfinite(w['pred_hr'])
        groups[label][k]=w['pred_hr']
    assert all(set(groups[k])==v[1] for k,v in wanted.items())
    assert {r['record'] for r in obj['videos']}==wanted.keys() and len(obj['videos'])==len(wanted)
    for row in obj['videos']:
        label=row['record']
        assert row['gt_hr']==wanted[label][0] and row['windows']==len(groups[label])
        assert abs(row['pred_hr']-statistics.mean(groups[label].values()))<1.e-10
    score=base.score(obj['videos'])
    assert all(abs(score[k]-obj['metrics'][k])<1.e-10 for k in score)
    return score


def receipt(epoch,records):
    d=epoch_dir(epoch)
    c=commit(epoch)
    p=d/'validation.json'
    x=read(str(d/'validation_receipt.json'))
    assert x['epoch']==epoch and x['checkpoint_sha256']==c['full_state_sha256']
    assert x['validation_manifest_sha256']==VAL_SHA and x['validation_sha256']==sha(p)
    m=recalc(p,records)
    assert x['metrics']==m
    return m


def validate(epoch,enc,head,records):
    d=epoch_dir(epoch)
    c=load_epoch(epoch,enc,head)
    path=str(d.relative_to(ROOT)/'validation')
    base.evaluate(enc,head,records,path)
    p=d/'validation.json'
    sync(p)
    out=recalc(p,records)
    write(str(d.relative_to(ROOT)/'validation_receipt.json'),
          dict(epoch=epoch,checkpoint_sha256=c['full_state_sha256'],validation_manifest_sha256=VAL_SHA,
               validation_sha256=sha(p),metrics=out))
    sync(d/'validation_receipt.json')
    sync(d)
    print('VALIDATED',epoch,json.dumps(out),flush=True)
    return out


def write_history(results):
    p=ROOT/'validation_history.csv'
    tmp=p.with_name('.'+p.name+f'.{os.getpid()}')
    with tmp.open('x',newline='') as f:
        out=csv.writer(f)
        out.writerow(['epoch','recordings','mae','rmse','r','sd','checkpoint_sha256'])
        for e,m in results.items():
            state=read(str(epoch_dir(e)/'commit.json'))
            out.writerow([e,m['n'],m['mae'],m['rmse'],m['r'],m['sd'],state['full_state_sha256']])
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,p)
    best=min(results,key=lambda e:(results[e]['mae'],e))
    write('status.json',dict(state='running',trained_epochs=max(results),validated_epochs=len(results),
                             best_epoch_so_far=best,best_validation=results[best],
                             at=time.strftime('%FT%T%z'),gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES']))


def train_one(enc,head,opt,sched,data,epoch,steps,n):
    base.seed(SEED+epoch)
    enc.train()
    head.train()
    ds=base.LegacyWindows(data,epoch)
    assert len(ds)==n
    params=list(enc.parameters())+list(head.parameters())
    now=time.monotonic()
    records=[]
    opt.zero_grad(set_to_none=True)
    for j,(v,w,y,*_) in enumerate(base.loader(ds)):
        z,wloss,hloss=base.calc(enc,head,v,w,y)
        if not torch.isfinite(z):
            raise ValueError(f'Invalid loss at epoch {epoch}, batch {j+1}')
        size=min(base.BATCH*base.ACCUM,n-(j//base.ACCUM)*(base.ACCUM*base.BATCH))
        (z*(len(v)/size)).backward()
        records.append((float(z.detach()),float(wloss.detach()),float(hloss.detach()),len(v)))
        if (j+1)%base.ACCUM==0 or (j+1)*base.BATCH>=n:
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        if j%60==0:
            print('STEP',epoch,j+1,'of',math.ceil(n/base.BATCH),round(time.monotonic()-now,1),flush=True)
    assert sum(x[-1] for x in records)==n and sched.last_epoch==epoch*steps
    loss=[sum(z[k]*z[-1] for z in records)/n for k in range(3)]
    result=dict(epoch=epoch,windows=n,loss=loss[0],wave_loss=loss[1],hr_loss=loss[2],
                seconds=time.monotonic()-now,updates_total=sched.last_epoch,lr=float(opt.param_groups[0]['lr']))
    save_epoch(enc,head,opt,sched,result)
    print('EPOCH_DONE',json.dumps(result),flush=True)


def copy_atomic(source,name):
    p=ROOT/name
    tmp=p.with_name('.'+p.name+f'.{os.getpid()}')
    shutil.copyfile(source,tmp)
    sync(tmp)
    os.replace(tmp,p)


def finish(enc,head,train,val):
    results={e:receipt(e,val) for e in range(1,EPOCHS+1)}
    assert len(results)==EPOCHS
    best=min(results,key=lambda e:(results[e]['mae'],e))
    selected=commit(best)
    choice=dict(epoch=best,metrics=results[best],candidate_epochs=EPOCHS,rule='lowest recording MAE on the 12 held-out validation subjects',checkpoint_sha256=selected['full_state_sha256'],history_sha256=sha(ROOT/'validation_history.csv'))
    if (ROOT/'selection.json').is_file():
        assert read('selection.json')==choice
    else:
        write('selection.json',choice)
    if not (ROOT/'final_provenance.json').is_file():
        load_epoch(best,enc,head)
        copy_atomic(epoch_dir(best)/'full_state.pt','final.pt')
        base.publish_weight('encoder.pt',enc.state_dict())
        base.publish_weight('hr_head.pt',head.state_dict())
        assert sha(ROOT/'final.pt')==selected['full_state_sha256']
        write('final_provenance.json',dict(phase='final',epoch=best,trained_total_epochs=EPOCHS,
              train_subjects=74,verified_validation_epochs=EPOCHS,refit=False,heldout='VIPL Fold 1',
              selection_sha256=sha(ROOT/'selection.json'),checkpoint_sha256=sha(ROOT/'final.pt'),
              encoder_sha256=sha(ROOT/'encoder.pt'),hr_head_sha256=sha(ROOT/'hr_head.pt'),
              config_sha256=sha(ROOT/'long_config.json'),fold1_seen_during_training_or_selection=False))
    f=read('final_provenance.json')
    assert f['epoch']==best and f['checkpoint_sha256']==selected['full_state_sha256']==sha(ROOT/'final.pt')
    t=ROOT/'test_manifest.json'
    if not t.is_file():
        subprocess.run([sys.executable,'-Bu',str(ROOT/'prepare.py'),'test'],check=True,cwd=ROOT)
    sample=read('test_manifest.json')['recordings']
    assert len(sample)==467 and len({x['subject'] for x in sample})==21
    assert {x['official_fold'] for x in sample}=={1}
    if os.getenv('VIPL_REFERENCE_SHA256'):
        assert sha(ROOT/'official_reference.json')==os.environ['VIPL_REFERENCE_SHA256']
    ref=read('official_reference.json')['references']
    assert {x['record']:x['record_reference'] for x in sample}=={k:x['reference'] for k,x in ref.items()}
    assert {x['subject'] for x in sample}.isdisjoint({x['subject'] for x in train+val})
    if not (ROOT/'test_result.json').is_file():
        load_epoch(best,enc,head)
        base.evaluate(enc,head,sample,'test_result')
    m=recalc(ROOT/'test_result.json',sample)
    write('test_receipt.json',dict(selected_epoch=best,checkpoint_sha256=selected['full_state_sha256'],
                                  result_sha256=sha(ROOT/'test_result.json'),manifest_sha256=sha(t),
                                  metrics=m,complete=True))
    write('status.json',dict(state='complete',trained_epochs=EPOCHS,validated_epochs=EPOCHS,
                             best_epoch=best,validation=choice['metrics'],test=m,at=time.strftime('%FT%T%z')))
    print('LONG200_DONE',best,json.dumps(m),flush=True)


def worker(index):
    card=base.check(index)
    if not card or card['gpu_uuid']!=os.environ['CUDA_VISIBLE_DEVICES']:
        sys.exit(75)
    assert index in (2,4) and torch.cuda.device_count()==1
    assert torch.cuda.is_bf16_supported()
    torch.set_num_threads(1)
    train,val=check_manifest()
    RUNS.mkdir(exist_ok=True)
    assert shutil.disk_usage(ROOT).free>5*1024**3
    enc,head=base.init()
    if not (ROOT/'pilot_ok.json').is_file():
        base.preview(enc,head,train,val)
        write('pilot_ok.json',dict(passed=True,gpu_index=index,gpu_uuid=card['gpu_uuid'],bytes_reserved=torch.cuda.max_memory_reserved()))
        enc,head=base.init()
    n=len(base.LegacyWindows(train,1))
    steps=math.ceil(n/(base.BATCH*base.ACCUM))
    opt=torch.optim.AdamW(list(enc.parameters())+list(head.parameters()),lr=1e-4,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=1e-4,epochs=EPOCHS,steps_per_epoch=steps,pct_start=.1)
    present=sorted(int(p.name.split('_')[-1]) for p in RUNS.glob('epoch_[0-9][0-9][0-9]'))
    assert present==list(range(1,len(present)+1)) and len(present)<=EPOCHS
    results={}
    if present:
        for e in present:
            d=epoch_dir(e)
            if (d/'validation_receipt.json').is_file():
                results[e]=receipt(e,val)
            else:
                assert e==present[-1]
                results[e]=validate(e,enc,head,val)
        load_epoch(present[-1],enc,head,opt,sched)
        write_history(results)
    for e in range(len(present)+1,EPOCHS+1):
        train_one(enc,head,opt,sched,train,e,steps,n)
        results[e]=validate(e,enc,head,val)
        write_history(results)
    finish(enc,head,train,val)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--worker',type=int)
    a=p.parse_args()
    if a.worker is not None:
        worker(a.worker)
        return
    assert not any(shutil.which(q) for q in ('squeue','qstat','bjobs'))
    with (ROOT/'long200.lock').open('a') as control, (base.OLD/'evaluate.lock').open('a') as device:
        fcntl.flock(control,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(device,fcntl.LOCK_EX|fcntl.LOCK_NB)
        attempts=0
        while True:
            for idx in (2,4):
                card=base.check(idx)
                if not card:
                    continue
                for _ in range(3):
                    time.sleep(1)
                    if not base.check(idx,card):
                        break
                else:
                    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=card['gpu_uuid'],
                             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',USE_TF='0')
                    f=ROOT/f'worker_{time.time_ns()}.log'
                    print('LEASE',idx,card['gpu_uuid'],f.name,flush=True)
                    with f.open('x') as log:
                        ret=subprocess.call([sys.executable,'-Bu',str(ROOT/'long200.py'),'--worker',str(idx)],
                                            env=env,stdout=log,stderr=subprocess.STDOUT)
                    if ret==0:
                        return
                    if ret==75:
                        continue
                    tail=f.read_text(errors='replace')[-6000:]
                    print('WORKER_EXIT',ret,tail,flush=True)
                    transient=any(q in tail for q in ('CUDA error: unknown error','CUDA driver error','DataLoader worker',
                                                      'GPU is lost','Input/output error','CUDA-capable device is busy'))
                    if not transient or attempts>=2:
                        write('blocked.json',dict(returncode=ret,worker_log=f.name,tail=tail,new_attempts=attempts))
                        sys.exit(ret)
                    attempts+=1
                    print('RESUME_FROM_LAST_CHECKPOINT',attempts,flush=True)
                    time.sleep(15)
            print('WAITING_FOR_VERIFIED_GPU',flush=True)
            time.sleep(20)


if __name__=='__main__':
    main()
