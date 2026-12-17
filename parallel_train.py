"""Resume the same 200-epoch training schedule while a separate GPU validates checkpoints."""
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
OLD_SESSION='vipl_legacy_fp200_batch'
VALIDATION_SESSION='vipl_legacy_fp_val'


def pane_pid():
    p=subprocess.run(['tmux','display-message','-p','-t',OLD_SESSION,'#{pane_pid}'],
                     capture_output=True,text=True)
    return int(p.stdout.strip()) if p.returncode==0 else None


def handoff():
    pid=pane_pid()
    if pid is None:
        raise RuntimeError('Expected existing GPU 2 training session not found')
    p=Path('/proc')/str(pid)
    assert p.stat().st_uid==os.getuid() and p.joinpath('cwd').resolve()==ROOT
    assert 'batch200.py' in p.joinpath('cmdline').read_bytes().decode()
    rows=batch.checkpoints()
    assert rows and rows[-1]<200
    previous=rows[-1]
    while pane_pid()==pid:
        last=batch.checkpoints()[-1]
        if last>previous:
            commit=run.commit(last)
            run.write('parallel_training_handoff.json',dict(epoch=last,checkpoint_sha256=commit['full_state_sha256'],
                      old_pane_pid=pid,at=time.strftime('%FT%T%z')))
            subprocess.run(['tmux','send-keys','-t',OLD_SESSION,'C-c'],check=True)
            print('HANDOFF_AT_SAVED_EPOCH',last,flush=True)
            for _ in range(40):
                if pane_pid() is None:
                    return
                time.sleep(1)
            raise RuntimeError('Old training session did not exit')
        time.sleep(.25)
    raise RuntimeError('Old trainer exited before the planned handoff')


def read_progress():
    p=ROOT/'parallel_validation_status.json'
    if p.is_file():
        return run.read(p.name)
    return {}


def update(phase,epoch):
    status=read_progress()
    out=dict(state=phase,trained_epochs=epoch,validated_epochs=status.get('validated_epochs',6),
             at=time.strftime('%FT%T%z'),gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'])
    if status:
        out.update(best_epoch_so_far=status['best_epoch_so_far'],best_validation=status['best_validation'],
                   validation_gpu_uuid=status['gpu_uuid'])
    run.write('status.json',out)


def final_results(enc,head,val):
    while True:
        ready=[i for i in range(1,201) if (run.epoch_dir(i)/'validation_receipt.json').is_file()]
        if len(ready)==200:
            return {i:run.receipt(i,val) for i in ready}
        # Take over remaining validation only when the independent evaluator is no longer active.
        with (ROOT/'parallel_validation.lock').open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                session=subprocess.run(['tmux','has-session','-t',VALIDATION_SESSION],
                                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                if session.returncode:
                    known={i:run.receipt(i,val) for i in ready}
                    print('EVALUATOR_NOT_RUNNING_FALLBACK',len(known),flush=True)
                    return batch.verified_batch(enc,head,val,known)
        update('awaiting_parallel_validation',200)
        time.sleep(10)


def worker():
    base_card=base.check(2)
    if not base_card or base_card['gpu_uuid']!=os.environ['CUDA_VISIBLE_DEVICES']:
        sys.exit(75)
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    torch.set_num_threads(1)
    train,val=run.check_manifest()
    assert shutil.disk_usage(ROOT).free>5*1024**3
    schedule=dict(train_gpu=2,validation_gpu=4,epochs=200,optimizer_state_preserved=True,
                  run_config_sha256=run.sha(ROOT/'long_config.json'),
                  train_controller_sha256=run.sha(Path(__file__)),
                  validation_controller_sha256=run.sha(ROOT/'parallel_validation.py'))
    if (ROOT/'parallel_schedule.json').is_file():
        assert run.read('parallel_schedule.json')==schedule
    else:
        run.write('parallel_schedule.json',schedule)
    rows=batch.checkpoints()
    assert rows
    n=len(base.LegacyWindows(train,1))
    steps=math.ceil(n/(base.BATCH*base.ACCUM))
    enc,head=base.init()
    opt=torch.optim.AdamW(list(enc.parameters())+list(head.parameters()),lr=1e-4,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=1e-4,epochs=run.EPOCHS,steps_per_epoch=steps,pct_start=.1)
    start=rows[-1]
    committed=run.load_epoch(start,enc,head,opt,sched)
    assert sched.last_epoch==start*steps
    run.write('parallel_training_resume.json',dict(epoch=start,checkpoint_sha256=committed['full_state_sha256'],
              optimizer_updates=sched.last_epoch,gpu_uuid=base_card['gpu_uuid'],at=time.strftime('%FT%T%z')))
    print('RESUMED_OK',start,'next',start+1,'steps',sched.last_epoch,flush=True)
    update('training_parallel_validation',start)
    for e in range(start+1,run.EPOCHS+1):
        run.train_one(enc,head,opt,sched,train,e,steps,n)
        run.commit(e)
        update('training_parallel_validation',e)
    assert len(batch.checkpoints())==200
    scores=final_results(enc,head,val)
    assert sorted(scores)==list(range(1,201))
    run.write_history(scores)
    run.finish(enc,head,train,val)


def launch():
    assert not any(shutil.which(q) for q in ('squeue','qstat','bjobs'))
    with (ROOT/'long200.lock').open('a') as lock, (base.OLD/'evaluate.lock').open('a') as guard:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        retries=0
        while True:
            card=base.check(2)
            if card:
                for _ in range(3):
                    time.sleep(1)
                    if not base.check(2,card):
                        break
                else:
                    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=card['gpu_uuid'],
                             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',USE_TF='0')
                    f=ROOT/f'parallel_training_worker_{time.time_ns()}.log'
                    print('TRAIN_GPU',2,card['gpu_uuid'],f.name,flush=True)
                    with f.open('x') as log:
                        code=subprocess.call([sys.executable,'-Bu',str(ROOT/'parallel_train.py'),'--worker'],
                                             env=env,stdout=log,stderr=subprocess.STDOUT)
                    if code==0:
                        return
                    if code!=75:
                        tail=f.read_text(errors='replace')[-6000:]
                        transient=any(x in tail for x in ('Input/output error','CUDA driver error','GPU is lost','DataLoader worker',
                                                          'CUDA error: unknown error','CUDA-capable device is busy'))
                        if not transient or retries>=2:
                            run.write('parallel_training_blocked.json',dict(exit=code,log=f.name,tail=tail))
                            print(tail,flush=True)
                            sys.exit(code)
                        retries+=1
                        time.sleep(20)
            print('WAIT_FOR_IDLE_TRAINING_GPU',flush=True)
            time.sleep(20)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--worker',action='store_true')
    p.add_argument('--handoff',action='store_true')
    a=p.parse_args()
    if a.worker:
        worker()
    else:
        if a.handoff:
            handoff()
        launch()
