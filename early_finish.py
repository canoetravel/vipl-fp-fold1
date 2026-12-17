"""Finalize a user-stopped training run without changing its saved checkpoints."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import long200 as run

ROOT=run.ROOT
base=run.base


def finalize(gpu):
    card=base.check(gpu)
    if not card or card['gpu_uuid']!=os.environ['CUDA_VISIBLE_DEVICES']:
        sys.exit(75)
    assert gpu in (2,4) and torch.cuda.device_count()==1
    torch.set_num_threads(1)
    train,val=run.check_manifest()
    cutoff=run.read('early_stop_cutoff.json')
    n=cutoff['cutoff_epoch']
    assert n==cutoff['saved_epochs']==cutoff['validation_receipts'] and 1<=n<run.EPOCHS
    present=sorted(int(x.name.split('_')[-1]) for x in run.RUNS.glob('epoch_[0-9][0-9][0-9]'))
    assert present==list(range(1,n+1))
    assert run.commit(n)['full_state_sha256']==cutoff['last_checkpoint_sha256']
    results={e:run.receipt(e,val) for e in present}
    best=min(results,key=lambda e:(results[e]['mae'],e))
    state=run.commit(best)
    run.write_history(results)
    selection=dict(epoch=best,metrics=results[best],candidate_epochs=n,planned_epochs=run.EPOCHS,
                   stop_rule='manual stop after last sealed checkpoint',
                   criterion='minimum recording MAE on 12 validation subjects, earliest tie',
                   checkpoint_sha256=state['full_state_sha256'],
                   history_sha256=run.sha(ROOT/'validation_history.csv'),
                   cutoff_sha256=run.sha(ROOT/'early_stop_cutoff.json'))
    if (ROOT/'selection.json').is_file():
        assert run.read('selection.json')==selection
    else:
        run.write('selection.json',selection)
    print('EARLY_SELECTION',json.dumps(selection),flush=True)

    enc,head=base.init()
    run.load_epoch(best,enc,head)
    if not (ROOT/'final_provenance.json').is_file():
        run.copy_atomic(run.epoch_dir(best)/'full_state.pt','final.pt')
        base.publish_weight('encoder.pt',enc.state_dict())
        base.publish_weight('hr_head.pt',head.state_dict())
        assert run.sha(ROOT/'final.pt')==state['full_state_sha256']
        run.write('final_provenance.json',dict(phase='final',epoch=best,trained_total_epochs=n,
                  originally_planned_epochs=run.EPOCHS,train_subjects=74,verified_validation_epochs=n,
                  refit=False,heldout='VIPL Fold 1',selection_sha256=run.sha(ROOT/'selection.json'),
                  checkpoint_sha256=state['full_state_sha256'],encoder_sha256=run.sha(ROOT/'encoder.pt'),
                  hr_head_sha256=run.sha(ROOT/'hr_head.pt'),config_sha256=run.sha(ROOT/'long_config.json'),
                  fold1_seen_during_training_or_selection=False,early_stop=True))
    f=run.read('final_provenance.json')
    assert f['epoch']==best and f['trained_total_epochs']==n
    assert f['checkpoint_sha256']==state['full_state_sha256']==run.sha(ROOT/'final.pt')
    run.write('status.json',dict(state='testing_after_manual_stop',trained_epochs=n,validated_epochs=n,
              best_epoch=best,validation=results[best],at=time.strftime('%FT%T%z')))
    t=ROOT/'test_manifest.json'
    if not t.is_file():
        subprocess.run([sys.executable,'-Bu',str(ROOT/'prepare.py'),'test'],check=True,cwd=ROOT)
    test=run.read(t.name)['recordings']
    assert len(test)==467 and len({x['subject'] for x in test})==21
    assert {x['official_fold'] for x in test}=={1}
    ref=run.read('official_reference.json')['references']
    assert {x['record']:x['record_reference'] for x in test}=={k:v['reference'] for k,v in ref.items()}
    assert {x['subject'] for x in test}.isdisjoint({x['subject'] for x in train+val})
    p=ROOT/'test_result.json'
    if not p.is_file():
        base.evaluate(enc,head,test,p.stem)
    m=run.recalc(p,test)
    run.write('test_receipt.json',dict(selected_epoch=best,checkpoint_sha256=state['full_state_sha256'],
              result_sha256=run.sha(p),manifest_sha256=run.sha(t),cutoff_epoch=n,metrics=m,complete=True))
    run.write('parallel_validation_status.json',dict(state='complete_early_stop',validated_epochs=n,
              highest_validated_epoch=n,best_epoch_so_far=best,best_validation=results[best],
              at=time.strftime('%FT%T%z')))
    run.write('status.json',dict(state='complete_early_stop',trained_epochs=n,validated_epochs=n,
              best_epoch=best,validation=results[best],test=m,at=time.strftime('%FT%T%z')))
    print('EARLY_STOP_TEST_DONE',best,json.dumps(m),flush=True)


def start():
    with (ROOT/'long200.lock').open('a') as train, (ROOT/'parallel_validation.lock').open('a') as valid, (base.OLD/'evaluate.lock').open('a') as guard:
        for lock in (train,valid,guard):
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for gpu in (2,4):
                card=base.check(gpu)
                if not card:
                    continue
                for _ in range(3):
                    time.sleep(1)
                    if not base.check(gpu,card):
                        break
                else:
                    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=card['gpu_uuid'],
                             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',USE_TF='0')
                    print('TEST_GPU',gpu,card['gpu_uuid'],flush=True)
                    rc=subprocess.call([sys.executable,'-Bu',str(ROOT/'early_finish.py'),'--gpu',str(gpu)],env=env)
                    if rc!=75:
                        sys.exit(rc)
            print('WAIT_FOR_IDLE_TEST_GPU',flush=True)
            time.sleep(15)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',type=int)
    a=p.parse_args()
    start() if a.gpu is None else finalize(a.gpu)
