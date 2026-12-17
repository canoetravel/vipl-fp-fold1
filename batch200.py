"""Continue the existing checkpoint sequence and validate it after training finishes."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

import torch

import long200 as run

ROOT, RUNS = run.ROOT, run.RUNS
base = run.base
OLD_SESSION = 'vipl_legacy_fp200'


def checkpoints():
    found = sorted(int(p.name.split('_')[-1]) for p in RUNS.glob('epoch_[0-9][0-9][0-9]'))
    assert found == list(range(1, len(found) + 1)) and len(found) <= run.EPOCHS
    return found


def record_schedule():
    path = ROOT/'batch_schedule.json'
    expected = dict(train='save full checkpoint every epoch', validation='after epoch 200',
                    existing_validations='reuse only verified receipts',
                    test='one checkpoint chosen by unrounded recording-level validation MAE',
                    initial_config_sha256=run.sha(ROOT/'long_config.json'),
                    controller_sha256=run.sha(Path(__file__)))
    if path.is_file():
        assert run.read(path.name) == expected
    else:
        run.write(path.name,expected)


def handoff():
    proc = subprocess.run(['tmux','display-message','-p','-t',OLD_SESSION,'#{pane_pid}'],
                          capture_output=True,text=True)
    if proc.returncode:
        return
    pid = int(proc.stdout.strip())
    p = Path('/proc')/str(pid)
    assert p.stat().st_uid == os.getuid()
    assert str(ROOT/'long200.py') in p.joinpath('cmdline').read_bytes().decode().replace('\0',' ') or (
        p.joinpath('cwd').resolve()==ROOT and 'long200.py' in p.joinpath('cmdline').read_bytes().decode())
    # During the original validation phase the completed epoch already has a verified commit.
    while p.exists():
        found = checkpoints()
        if found:
            epoch = found[-1]
            folder = run.epoch_dir(epoch)
            if not (folder/'validation_receipt.json').exists():
                c = run.commit(epoch)
                run.write('batch_handoff.json',dict(epoch=epoch,checkpoint_sha256=c['full_state_sha256'],
                                                   old_pane_pid=pid,at=time.strftime('%FT%T%z')))
                subprocess.run(['tmux','send-keys','-t',OLD_SESSION,'C-c'],check=True)
                print('HANDOFF_AT_SAVED_EPOCH',epoch,flush=True)
                break
        time.sleep(.5)
    for _ in range(45):
        alive=subprocess.run(['tmux','has-session','-t',OLD_SESSION],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        if alive.returncode:
            return
        time.sleep(1)
    raise RuntimeError('Old training pane still alive after checkpoint handoff')


def progress(state, trained, verified):
    obj=dict(state=state,trained_epochs=trained,validated_epochs=len(verified),
             at=time.strftime('%FT%T%z'),gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'])
    if verified:
        k=min(verified,key=lambda e:(verified[e]['mae'],e))
        obj.update(best_epoch_so_far=k,best_validation=verified[k])
    run.write('status.json',obj)


def reusable_loader(records):
    data=base.LegacyWindows(records)
    loader=base.DataLoader(data,batch_size=6,shuffle=False,pin_memory=True,
                           num_workers=base.WORKERS,multiprocessing_context='spawn',persistent_workers=True)
    return data,loader


@torch.inference_mode()
def infer(enc,head,records,data,loader):
    enc.eval()
    head.eval()
    grouped={r['record']:[] for r in records}
    predictions=[]
    for v,_,_,indices,refs,starts in loader:
        preds=head(enc(base.prepare(v))[0]).detach().cpu().tolist()
        for idx,ref,start,pred in zip(indices.tolist(),refs.tolist(),starts.tolist(),preds):
            row=records[idx]
            recording=data.ids[idx]
            assert row['record']==recording and ref==row['record_reference'] and math.isfinite(pred)
            grouped[recording].append(pred)
            predictions.append(dict(record=recording,start=start,pred_hr=pred))
    assert len(predictions)==len(data) and len({(r['record'],r['start']) for r in predictions})==len(data)
    videos=[dict(record=r['record'],gt_hr=r['record_reference'],pred_hr=statistics.mean(grouped[r['record']]),
                 windows=len(grouped[r['record']])) for r in records]
    return dict(metrics=base.score(videos),videos=videos,windows=predictions,precision='fp32',batch_size=6)


def verified_batch(enc,head,val,results):
    data,loader=reusable_loader(val)
    if results:
        reference=min(results)
        c=run.load_epoch(reference,enc,head)
        current=infer(enc,head,val,data,loader)
        source=run.read(str(run.epoch_dir(reference)/'validation.json'))
        source_rows={(r['record'],r['start']):r['pred_hr'] for r in source['windows']}
        new_rows={(r['record'],r['start']):r['pred_hr'] for r in current['windows']}
        assert source_rows.keys()==new_rows.keys()
        max_abs=max(abs(v-new_rows[k]) for k,v in source_rows.items())
        # Compare the new loader with the original saved predictions before it may affect selection.
        use_reusable=max_abs<=1e-4
        run.write('batch_validation_replay.json',dict(epoch=reference,checkpoint_sha256=c['full_state_sha256'],
                  same_windows=len(source_rows),max_prediction_difference_bpm=max_abs,persistent_loader=use_reusable))
    else:
        use_reusable=False
    for e in range(1,run.EPOCHS+1):
        if e in results:
            continue
        if use_reusable:
            c=run.load_epoch(e,enc,head)
            d=run.epoch_dir(e)
            result=infer(enc,head,val,data,loader)
            result['phase']=str(d.relative_to(ROOT)/'validation')
            p=d/'validation.json'
            run.write(str(p.relative_to(ROOT)),result)
            run.sync(p)
            m=run.recalc(p,val)
            receipt=d/'validation_receipt.json'
            run.write(str(receipt.relative_to(ROOT)),dict(epoch=e,checkpoint_sha256=c['full_state_sha256'],
                      validation_manifest_sha256=run.VAL_SHA,validation_sha256=run.sha(p),metrics=m))
            run.sync(receipt)
            run.sync(d)
            results[e]=run.receipt(e,val)
        else:
            results[e]=run.validate(e,enc,head,val)
        results=dict(sorted(results.items()))
        run.write_history(results)
        progress('batch_validation',run.EPOCHS,results)
        print('BATCH_VALIDATED',e,json.dumps(results[e]),flush=True)
    del loader,data
    return results


def worker(index):
    card=base.check(index)
    if not card or card['gpu_uuid']!=os.environ['CUDA_VISIBLE_DEVICES']:
        sys.exit(75)
    assert index in (2,4)
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    torch.set_num_threads(1)
    train,val=run.check_manifest()
    assert shutil.disk_usage(ROOT).free>5*1024**3
    record_schedule()
    present=checkpoints()
    assert present
    results={}
    for e in present:
        run.commit(e)
        if (run.epoch_dir(e)/'validation_receipt.json').is_file():
            results[e]=run.receipt(e,val)
    enc,head=base.init()
    n=len(base.LegacyWindows(train,1))
    steps=math.ceil(n/(base.BATCH*base.ACCUM))
    opt=torch.optim.AdamW(list(enc.parameters())+list(head.parameters()),lr=1e-4,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=1e-4,epochs=run.EPOCHS,steps_per_epoch=steps,pct_start=.1)
    start=present[-1]
    c=run.load_epoch(start,enc,head,opt,sched)
    assert sched.last_epoch==start*steps
    run.write('batch_resume_latest.json',dict(checkpoint_epoch=start,checkpoint_sha256=c['full_state_sha256'],
              optimizer_updates=sched.last_epoch,gpu_uuid=card['gpu_uuid'],at=time.strftime('%FT%T%z')))
    progress('training_checkpoints',start,results)
    print('RESUMED_OK',start,'next',start+1,'updates',sched.last_epoch,'validated',len(results),flush=True)
    for epoch in range(start+1,run.EPOCHS+1):
        run.train_one(enc,head,opt,sched,train,epoch,steps,n)
        run.commit(epoch)
        progress('training_checkpoints',epoch,results)
    assert len(checkpoints())==run.EPOCHS
    assert not (ROOT/'test_result.json').exists() or len(results)==run.EPOCHS
    if len(results)<run.EPOCHS:
        progress('batch_validation',run.EPOCHS,results)
        results=verified_batch(enc,head,val,results)
    assert len(results)==run.EPOCHS
    run.write_history(results)
    run.finish(enc,head,train,val)


def launch():
    assert not any(shutil.which(q) for q in ('squeue','qstat','bjobs'))
    with (ROOT/'long200.lock').open('a') as control, (base.OLD/'evaluate.lock').open('a') as device:
        fcntl.flock(control,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(device,fcntl.LOCK_EX|fcntl.LOCK_NB)
        failures=0
        while True:
            for i in (2,4):
                card=base.check(i)
                if not card:
                    continue
                for _ in range(3):
                    time.sleep(1)
                    if not base.check(i,card):
                        break
                else:
                    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=card['gpu_uuid'],
                             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',USE_TF='0')
                    logfile=ROOT/f'batch_worker_{time.time_ns()}.log'
                    print('LEASE',i,card['gpu_uuid'],logfile.name,flush=True)
                    with logfile.open('x') as log:
                        rc=subprocess.call([sys.executable,'-Bu',str(ROOT/'batch200.py'),'--worker',str(i)],
                                      env=env,stdout=log,stderr=subprocess.STDOUT)
                    if rc==0:
                        return
                    if rc==75:
                        continue
                    tail=logfile.read_text(errors='replace')[-5000:]
                    print('WORKER_EXIT',rc,tail,flush=True)
                    transient=any(x in tail for x in ('CUDA error: unknown error','CUDA driver error','DataLoader worker',
                                                        'GPU is lost','Input/output error','CUDA-capable device is busy'))
                    if not transient or failures>=2:
                        run.write('batch_blocked.json',dict(returncode=rc,worker_log=logfile.name,tail=tail))
                        sys.exit(rc)
                    failures+=1
                    time.sleep(20)
            print('WAIT_FOR_GPU',flush=True)
            time.sleep(20)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--handoff',action='store_true')
    p.add_argument('--worker',type=int)
    a=p.parse_args()
    if a.worker is not None:
        worker(a.worker)
    else:
        if a.handoff:
            handoff()
        launch()
