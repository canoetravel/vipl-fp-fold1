import os,sys,time,fcntl,subprocess as sp,shutil
from pathlib import Path
from gpu_gate import check
os.umask(0o077)
if not __debug__: sys.exit('Use Python without -O')
lock=open('run.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
for f in ['sources.sha256','generated.sha256','folds.sha256','manifest.sha256','project.sha256']:
    sp.run(['sha256sum','-c',f],check=True)
arm=Path('arm').read_text().strip()
assert arm=='joint' and Path('logs/parity.ok').is_file()
sp.run(['sha256sum','-c','train_hr.sha256'],check=True)
if shutil.which('squeue'):
    assert not sp.check_output(['squeue','-h','-w',os.uname().nodename]).strip()
assert not Path('evaluation_out/epoch_100/metrics.json').exists()
while True:
    for i in (int(os.environ['FP_GPU']),):
        info=check(i)
        if not info: continue
        for _ in range(3):
            time.sleep(2)
            if not check(i,info): break
        else:
            print(time.ctime(),i,info,flush=True)
            os.environ.update(PHYSICAL_GPU=str(i),CUDA_VISIBLE_DEVICES=info['gpu_uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID',
                              OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                              PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
            Path('run.pid').write_text(str(os.getpid()))
            os.set_inheritable(lock.fileno(),True)
            os.execv(sys.executable,[sys.executable,'-u','-B','run_vipl.py']+sys.argv[1:])
    print('waiting',time.ctime(),flush=True)
    time.sleep(30)
