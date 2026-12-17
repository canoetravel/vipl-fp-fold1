"""Retrospectively score the saved five-epoch checkpoints on the same Fold 1 test set."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import torch
import batch200 as batch
import long200 as run

base=run.base
OUT=HERE
EPOCHS=tuple(range(5,141,5))
REFERENCE=85
TEST_SHA=run.sha(ROOT/'test_manifest.json')
DEVICES=(2,4)


def rel(p):
    return str(p.relative_to(ROOT))


def folders(e):
    return OUT/f'epoch_{e:03d}'


def load_protocol():
    stop=run.read('early_stop_cutoff.json')
    assert stop['cutoff_epoch']==140 and stop['saved_epochs']==140 and stop['manual_stop']
    assert run.read('status.json')['state']=='complete_early_stop'
    assert run.sha(ROOT/'test_manifest.json')==TEST_SHA
    data=run.read('test_manifest.json')
    rows=data['recordings']
    assert len(rows)==467 and {r['official_fold'] for r in rows}=={1}
    assert len({r['subject'] for r in rows})==21
    assert len({r['record'] for r in rows})==len(rows)
    assert sum(len(r['windows']) for r in rows)==5424
    ref=run.read('official_reference.json')['references']
    assert {r['record']:r['record_reference'] for r in rows}=={k:v['reference'] for k,v in ref.items()}
    orig=run.read('test_receipt.json')
    assert orig['selected_epoch']==REFERENCE and orig['manifest_sha256']==TEST_SHA and orig['complete']
    assert run.sha(ROOT/'test_result.json')==orig['result_sha256']
    assert run.commit(REFERENCE)['full_state_sha256']==orig['checkpoint_sha256']
    return rows,orig


def receipt(e,rows):
    d=folders(e)
    m=run.read(rel(d/'receipt.json'))
    assert m['epoch']==e and m['manifest_sha256']==TEST_SHA
    assert m['checkpoint_sha256']==run.commit(e)['full_state_sha256']
    assert m['result_sha256']==run.sha(d/'predictions.json')
    score=run.recalc(d/'predictions.json',rows)
    assert m['metrics']==score
    return m


def save(e,rows,c,result,details):
    d=folders(e)
    d.mkdir(exist_ok=True)
    p=d/'predictions.json'
    run.write(rel(p),result)
    s=run.recalc(p,rows)
    assert s['n']==467
    m=dict(epoch=e,checkpoint_sha256=c['full_state_sha256'],manifest_sha256=TEST_SHA,
           result_sha256=run.sha(p),metrics=s,**details)
    run.write(rel(d/'receipt.json'),m)
    print('FOLD1_SCORED',e,json.dumps(s),flush=True)
    return m


def replay(enc,head,rows,orig,data,loader,gpu):
    seal=run.load_epoch(REFERENCE,enc,head)
    first=run.read('test_result.json')
    output=batch.infer(enc,head,rows,data,loader)
    a={(r['record'],r['start']):r['pred_hr'] for r in first['windows']}
    b={(r['record'],r['start']):r['pred_hr'] for r in output['windows']}
    assert a.keys()==b.keys() and len(a)==5424
    worst=max(abs(a[k]-b[k]) for k in a)
    delta={k:abs(output['metrics'][k]-orig['metrics'][k]) for k in orig['metrics']}
    proof=dict(epoch=REFERENCE,gpu=gpu,gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],
               checkpoint_sha256=seal['full_state_sha256'],same_windows=len(a),max_abs_difference_bpm=worst,metric_delta=delta)
    run.write(rel(OUT/f'replay_gpu{gpu}.json'),proof)
    assert worst<=.06 and max(delta.values())<=.003,proof
    print('SAME_FOLD1_REPLAY_OK',json.dumps(proof),flush=True)


def worker(gpu,epochs):
    c=base.check(gpu)
    if not c or c['gpu_uuid']!=os.environ['CUDA_VISIBLE_DEVICES']:
        sys.exit(75)
    assert gpu in DEVICES and torch.cuda.device_count()==1
    torch.set_num_threads(1)
    rows,orig=load_protocol()
    enc,head=base.init()
    data,loader=batch.reusable_loader(rows)
    replay(enc,head,rows,orig,data,loader,gpu)
    for e in epochs:
        if (folders(e)/'receipt.json').is_file():
            receipt(e,rows)
            continue
        seal=run.load_epoch(e,enc,head)
        now=time.monotonic()
        result=batch.infer(enc,head,rows,data,loader)
        save(e,rows,seal,result,dict(source='new_scoring',gpu=gpu,
              gpu_uuid=c['gpu_uuid'],seconds=time.monotonic()-now))
    print('WORKER_DONE',gpu,flush=True)


def available():
    g={}
    for i in DEVICES:
        c=base.check(i)
        if c:
            for _ in range(3):
                time.sleep(1)
                if not base.check(i,c):
                    break
            else:
                g[i]=c['gpu_uuid']
    return g


def launch_worker(i,u,epochs):
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=u,
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',USE_TF='0')
    p=OUT/f'gpu{i}_{time.time_ns()}.log'
    args=[sys.executable,'-Bu',str(Path(__file__).resolve()),'--worker',str(i),*[str(e) for e in epochs]]
    print('GPU_ASSIGNMENT',i,u,epochs,p.name,flush=True)
    with p.open('x') as log:
        code=subprocess.call(args,env=env,stdout=log,stderr=subprocess.STDOUT)
    if code not in (0,75):
        print(p.read_text(errors='replace')[-4500:],flush=True)
        raise RuntimeError(f'GPU {i} returned {code}')


def summarize(rows):
    metrics=[receipt(e,rows) for e in EPOCHS]
    best=min(metrics,key=lambda x:(x['metrics']['mae'],x['epoch']))
    with (OUT/'recording_metrics.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(('epoch','recordings','mae','rmse','r','sd','checkpoint_sha256'))
        for x in metrics:
            m=x['metrics']
            w.writerow([x['epoch'],*[m[k] for k in ('n','mae','rmse','r','sd')],x['checkpoint_sha256']])
    overview=dict(complete=True,epochs=list(EPOCHS),scored_count=len(metrics),best=best,
                  selection='minimum unrounded recording-level Fold 1 MAE, earliest tie; retrospective test ranking',
                  previously_validation_selected_epoch=REFERENCE,manifest_sha256=TEST_SHA,
                  metrics_csv_sha256=run.sha(OUT/'recording_metrics.csv'))
    run.write(rel(OUT/'summary.json'),overview)
    print('FOLD1_SWEEP_DONE',json.dumps(overview),flush=True)


def launch():
    assert not any(shutil.which(q) for q in ('squeue','qstat','bjobs'))
    with (OUT/'sweep.lock').open('a') as lock,(base.OLD/'evaluate.lock').open('a') as guard:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,orig=load_protocol()
        if not (folders(REFERENCE)/'receipt.json').is_file():
            save(REFERENCE,rows,run.commit(REFERENCE),run.read('test_result.json'),
                 dict(source='verified_prior_fold1',original_result_sha256=orig['result_sha256']))
        while True:
            pending=[e for e in EPOCHS if not (folders(e)/'receipt.json').is_file()]
            if not pending:
                break
            g=available()
            if not g:
                print('WAIT_SAFE_IDLE_GPU',flush=True)
                time.sleep(20)
                continue
            with ThreadPoolExecutor(len(g)) as pool:
                tasks=[pool.submit(launch_worker,i,u,pending[j::len(g)]) for j,(i,u) in enumerate(g.items()) if pending[j::len(g)]]
                for task in tasks:
                    task.result()
        summarize(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--worker',type=int)
    p.add_argument('epochs',nargs='*',type=int)
    a=p.parse_args()
    if a.worker is None:
        launch()
    else:
        assert a.epochs and set(a.epochs)<=set(EPOCHS)
        worker(a.worker,a.epochs)
