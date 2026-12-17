"""Validate sealed training checkpoints on physical GPU 4 while GPU 2 trains."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

import batch200 as batch
import long200 as run

ROOT=run.ROOT
base=run.base
GPU=4
STATE='parallel_validation_status.json'


def verified_history(records):
    results={}
    for e in batch.checkpoints():
        d=run.epoch_dir(e)
        if (d/'validation_receipt.json').is_file():
            results[e]=run.receipt(e,records)
    return results


def calibrate(enc,head,records,data,loader,old):
    e=min(old)
    seal=run.load_epoch(e,enc,head)
    original=run.read(str(run.epoch_dir(e)/'validation.json'))
    new=batch.infer(enc,head,records,data,loader)
    saved={(r['record'],r['start']):r['pred_hr'] for r in original['windows']}
    again={(r['record'],r['start']):r['pred_hr'] for r in new['windows']}
    assert saved.keys()==again.keys() and len(saved)==3073
    max_delta=max(abs(y-again[k]) for k,y in saved.items())
    differences={k:abs(new['metrics'][k]-original['metrics'][k]) for k in original['metrics']}
    check=dict(epoch=e,checkpoint_sha256=seal['full_state_sha256'],
               n_windows=len(saved),max_delta_bpm=max_delta,metric_deltas=differences,
               gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'])
    run.write('parallel_gpu_replay.json',check)
    assert max_delta<=.06 and max(differences.values())<=.003,check
    print('PARALLEL_PREFLIGHT_OK',json.dumps(check),flush=True)


def save(epoch,enc,head,records,data,loader):
    c=run.load_epoch(epoch,enc,head)
    d=run.epoch_dir(epoch)
    assert not (d/'validation_receipt.json').exists()
    out=batch.infer(enc,head,records,data,loader)
    out['phase']=str(d.relative_to(ROOT)/'validation')
    p=d/'validation.json'
    run.write(str(p.relative_to(ROOT)),out)
    run.sync(p)
    m=run.recalc(p,records)
    f=d/'validation_receipt.json'
    run.write(str(f.relative_to(ROOT)),dict(epoch=epoch,checkpoint_sha256=c['full_state_sha256'],
              validation_manifest_sha256=run.VAL_SHA,validation_sha256=run.sha(p),metrics=m,
              evaluation_gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES']))
    run.sync(f)
    run.sync(d)
    assert run.receipt(epoch,records)==m
    print('PARALLEL_VALIDATED',epoch,json.dumps(m),flush=True)
    return m


def status(results):
    best=min(results,key=lambda e:(results[e]['mae'],e))
    run.write(STATE,dict(state='complete' if len(results)==200 else 'validating',
              validated_epochs=len(results),highest_validated_epoch=max(results),
              best_epoch_so_far=best,best_validation=results[best],
              gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],at=time.strftime('%FT%T%z')))


def worker():
    c=base.check(GPU)
    if not c or c['gpu_uuid']!=os.environ['CUDA_VISIBLE_DEVICES']:
        sys.exit(75)
    assert torch.cuda.device_count()==1
    torch.set_num_threads(1)
    _,val=run.check_manifest()
    enc,head=base.init()
    data,loader=batch.reusable_loader(val)
    results=verified_history(val)
    assert results and len(results)<=200
    calibrate(enc,head,val,data,loader,results)
    status(results)
    while len(results)<200:
        available=batch.checkpoints()
        for e in available:
            if e in results:
                continue
            d=run.epoch_dir(e)
            results[e]=run.receipt(e,val) if (d/'validation_receipt.json').is_file() else save(e,enc,head,val,data,loader)
            status(results)
        if len(results)<200 and len(results)==len(available):
            time.sleep(5)
    print('ALL_200_VALIDATED',flush=True)


def launch():
    assert not any(shutil.which(x) for x in ('squeue','qstat','bjobs'))
    with (ROOT/'parallel_validation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        attempts=0
        while True:
            chosen=base.check(GPU)
            if chosen:
                for _ in range(3):
                    time.sleep(1)
                    if not base.check(GPU,chosen):
                        break
                else:
                    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=chosen['gpu_uuid'],
                             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',USE_TF='0')
                    print('VALIDATION_GPU',GPU,chosen['gpu_uuid'],flush=True)
                    f=ROOT/f'parallel_worker_{time.time_ns()}.log'
                    with f.open('x') as log:
                        code=subprocess.call([sys.executable,'-Bu',str(ROOT/'parallel_validation.py'),'--worker'],
                                             env=env,stdout=log,stderr=subprocess.STDOUT)
                    if code==0:
                        return
                    if code!=75:
                        tail=f.read_text(errors='replace')[-4500:]
                        if attempts>=2 or not any(x in tail for x in ('DataLoader worker','CUDA error: unknown error',
                                                                 'GPU is lost','Input/output error')):
                            run.write('parallel_validation_blocked.json',dict(exit=code,log=f.name,tail=tail))
                            print(tail,flush=True)
                            sys.exit(code)
                        attempts+=1
            print('WAIT_FOR_IDLE_VALIDATION_GPU',GPU,flush=True)
            time.sleep(20)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--worker',action='store_true')
    args=p.parse_args()
    worker() if args.worker else launch()
