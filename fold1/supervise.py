"""Run only Fold 1 FP. Independent two-rank probes, waveform fit, HR fit, fixed final evaluation."""
from pathlib import Path
import sys,time,json,os,re,subprocess,hashlib,fcntl,shutil,traceback
from xml.etree import ElementTree as ET
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
LOG=ROOT/'logs'
STATUS=ROOT/'status.json'
PINS={"split":"ba4090deabc8f5baf0fc75c3d06b41ec6f88f6c274b0eadd5f18bcd0ac33fe4c","counts":[9781,9094,8954,9914,9854],"train":"80b68d9bf1fcd91346e2d7c76d2d37c0bd40a436f89f588078c19b1fd3ca6e7d","test":"62fdb167181390fe763ebf5f82f80eef7398424784592fbb47b1e45dc4e5e585"}
POOL=(6,7,5,4,3,2,1,0)
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def status(stage,**info):
    event=dict(stage=stage,host='161',pid=os.getpid(),at=time.strftime('%FT%T%z'),**info)
    tmp=ROOT/f'.status-{os.getpid()}'
    tmp.write_text(json.dumps(event,indent=2))
    os.replace(tmp,STATUS)
    print(json.dumps(event),flush=True)
def check_files():
    spec=read(ROOT/'execution.json')
    for f,digest in spec['programs'].items():
        assert sha(ROOT/f)==digest,f
    assert sha(ROOT/'manifests/split.json')==PINS['split']
    assert shutil.disk_usage(ROOT).free>3*1024**3
    assert str(ROOT)==spec['root'] and Path(sys.executable)==Path(spec['python'])

def run_query(cmd):
 a=subprocess.run(cmd,capture_output=True,text=True,timeout=7)
 if a.returncode:raise RuntimeError((a.stderr or a.stdout).strip()[:220])
 return a.stdout

def integer(s,unit):
 m=re.fullmatch(r"\s*(\d+)\s*"+re.escape(unit)+r"\s*",s or "")
 if not m:raise ValueError("Invalid NVIDIA response")
 return int(m[1])

def physical(index):
 # Compute and graphics contexts are independently checked, with only root Xorg permitted.
 xml=run_query(["nvidia-smi","-q","-x","-i",str(index)])
 root=ET.fromstring(xml)
 rows=root.findall("gpu")
 if len(rows)!=1 or rows[0].find("processes") is None:raise ValueError("GPU process listing unavailable")
 g=rows[0]
 u=g.findtext("uuid")
 b=g.findtext("pci/pci_bus_id")
 name=g.findtext("product_name")
 used=integer(g.findtext("fb_memory_usage/used"),"MiB")
 util=integer(g.findtext("utilization/gpu_util"),"%")
 if not u or not re.fullmatch(r"GPU-[0-9a-fA-F-]+",u) or not b or not name:raise ValueError("Ambiguous physical GPU identity")
 compute=run_query(["nvidia-smi","-i",str(index),"--query-compute-apps=pid","--format=csv,noheader,nounits"]).strip()
 if compute:raise RuntimeError("Compute contexts present")
 details=[]
 for p in g.findall("./processes/process_info"):
  pid=int(p.findtext("pid"))
  fs=Path("/proc")/str(pid)
  kind=p.findtext("type")
  amount=integer(p.findtext("used_memory"),"MiB")
  cmd=(fs/"comm").read_text().strip()
  e=(p.findtext("process_name") or "").strip()
  if kind!="G" or fs.stat().st_uid!=0 or cmd.lower()!="xorg" or Path(e).name.lower()!="xorg" or amount>64:
   raise RuntimeError("Non-system graphical or ambiguous context present")
  details.append({"pid":pid,"uid":0,"name":cmd,"type":kind,"memory_mib":amount})
 if util!=0 or used>80:raise RuntimeError("Memory or utilization indicates the device is not fully idle")
 return {"index":index,"uuid":u,"bus":b,"model":name,"used_mib":used,"system_graphics":details}


def health():
    keys='index,uuid,name,memory.used,utilization.gpu,temperature.gpu,ecc.errors.uncorrected.volatile.total,compute_mode'
    raw=run_query(['nvidia-smi','--query-gpu='+keys,'--format=csv,noheader,nounits'])
    rows={}
    for line in raw.splitlines():
        a=[s.strip() for s in line.split(',')]
        if len(a)!=8 or not a[0].isdigit():continue
        rows[int(a[0])]=a
    return rows

def eligible(rows,i):
    try:
        a=rows[i]
        return ('A100' in a[2] and int(a[3])<=80 and int(a[4])==0 and 5<int(a[5])<80
                and a[6]=='0' and a[7]=='Default')
    except (KeyError,ValueError):return False

def confirm(pair):
    for attempt in range(4):
        rows=health()
        for prior in pair:
            i=prior['index']
            if not eligible(rows,i) or rows[i][1]!=prior['uuid'] or physical(i)!=prior:
                raise RuntimeError('GPU no longer available')
        if attempt!=3:time.sleep(1.6)

def acquire(count,why):
    while True:
        status('checking_idle_GPUs',next=why,requested=count)
        try:
            rows=health()
            print('GPU_HEALTH',json.dumps(rows),flush=True)
            free=[]
            for i in POOL:
                if not eligible(rows,i):continue
                try:g=physical(i)
                except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired,ET.ParseError):continue
                if g['uuid']!=rows[i][1] or any(g['uuid']==v['uuid'] or g['bus']==v['bus'] for v in free):continue
                if free and g['model']!=free[0]['model']:continue
                free.append(g)
                if len(free)==count:break
            if len(free)==count:
                confirm(free)
                return free
        except (ValueError,OSError,RuntimeError,subprocess.TimeoutExpired,ET.ParseError) as ex:
            print('GPU_RECHECK',str(ex)[:300],flush=True)
        status('waiting_idle_GPUs',next=why,requested=count)
        time.sleep(45)

def execute(stage,args,cards=None,ddp=False):
    check_files()
    cards=cards or []
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=','.join(g['uuid'] for g in cards),
             VITAL_VIPL_F1_GPU_SELECTION=json.dumps(cards),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',NCCL_DEBUG='WARN',TOKENIZERS_PARALLELISM='false',
             PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    cmd=[sys.executable,'-B','-u']
    if ddp:cmd+=['-m','torch.distributed.run','--standalone','--nproc-per-node=2']
    cmd+=args
    logfile=LOG/(stage+'_'+str(time.time_ns())+'.log')
    with logfile.open('x') as fh:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=fh,stderr=subprocess.STDOUT)
        context={'worker':proc.pid,'gpus':[x['index'] for x in cards],'gpu_uuids':[x['uuid'] for x in cards],
                 'log':str(logfile),'command':cmd}
        status(stage,**context)
        rc=proc.wait()
    if rc!=0:
        raise RuntimeError(f'{stage} returned {rc}. See {logfile}')
    return logfile

def verify_input(part):
    manifest=ROOT/'manifests'/(part+'.json')
    assert sha(manifest)==PINS[part]
    records=read(manifest)['records']
    folders=[PROJECT/'records/VIPL'/r['record'] for r in records]
    while True:
        ready=sum((f/'rgb.npy').is_file() and (f/'pulse.npy').is_file() for f in folders)
        if ready==len(records):break
        status('awaiting_'+part+'_files',ready=ready,total=len(records))
        time.sleep(20)
    execute('verify_'+part,['vipl_inputs.py',part])

def completed(phase):
    f=ROOT/'runs'/phase/'final'
    if not f.exists():return False
    proof=read(f/'provenance.json')
    assert proof['phase']==phase and proof['epoch']==(10 if phase=='wave' else 200)
    assert not proof['test_read'] and proof['source_fingerprint']==PINS['train']
    assert set(proof['exports'])==({'encoder.pt'} if phase=='wave' else {'encoder.pt','hr_head.pt'})
    for name,info in proof['exports'].items():
        assert sha(f/name)==info['sha256']
    assert sha(f.parent/'run_info.json')==proof['run_info_sha256']
    if phase=='wave':assert proof['initialization']=='random_scratch'
    else:assert proof['initialization']['checkpoint_sha256']==sha(ROOT/'runs/wave/final/encoder.pt')
    return True

def run_phase(phase):
    if completed(phase):return
    out=ROOT/'runs'/phase
    resume=(out/'run_info.json').is_file()
    if resume:
        if '--resume' not in sys.argv:raise RuntimeError('Existing run requires an explicit resume')
        ckpts=sorted(out.glob('epoch-???/commit.json'))
        if not ckpts:raise RuntimeError('No committed epoch for resume')
        last=read(ckpts[-1])
        assert last['source_fingerprint']==PINS['train'] and last['phase']==phase
        keys=set(last['files'])
        assert {'optimizer.bin','scheduler.bin','random_states_0.pkl','random_states_1.pkl','model.safetensors'}<=keys
        if phase=='adapt':assert 'model_1.safetensors' in keys
        for k,v in last['files'].items():assert sha(ckpts[-1].parent/k)==v
    while True:
        pair=acquire(2,'probe_'+phase)
        log=execute('probe_'+phase,['train_fp.py','probe'],pair,True)
        marker='VIPL_F1_BF16_PREFLIGHT_PASS '
        checks=[json.loads(s.split(marker,1)[1]) for s in log.read_text().splitlines() if s.startswith(marker)]
        assert len(checks)==1
        probe=checks[0]
        assert probe['steps_per_rank']==2 and probe['logical_scheduler_steps']==4 and not probe['weights_saved']
        assert probe['real_source_fingerprint']==PINS['train'] and probe['mask']==[x['uuid'] for x in pair]
        assert probe['two_ranks']==2 and probe['cuda_bf16']
        time.sleep(2.6)
        try:confirm(pair)
        except (ValueError,OSError,RuntimeError,subprocess.TimeoutExpired,ET.ParseError):
            status('reselect_after_probe',next=phase)
            time.sleep(20)
            continue
        break
    execute(phase,['train_fp.py',phase]+(['--resume'] if resume else []),pair,True)
    assert completed(phase)
    status(phase+'_export_verified')

def main():
    os.umask(0o077)
    lock=(ROOT/'supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        status('checking_protocol')
        check_files()
        execute('cpu_protocol',['check_protocol.py'])
        if not completed('adapt'):
            verify_input('train')
            run_phase('wave')
            run_phase('adapt')
        assert completed('wave') and completed('adapt')
        result=ROOT/'evaluation/metrics.json'
        if not result.exists():
            verify_input('test')
            execute('fixed_epoch_test',['evaluate_fp.py'],acquire(1,'fixed_epoch_test'))
        data=read(result)
        assert data['metrics']['n']==9781 and data['details_sha256']==sha(ROOT/'evaluation/factorizephys_VIPL_fold1.json')
        status('complete',metrics=data['metrics'],weights=str(ROOT/'runs/adapt/final'),evaluation=str(result))
    except BaseException as ex:
        prev=read(STATUS) if STATUS.exists() else {}
        status('failed',error=str(ex)[:400],failed_stage=prev.get('stage'),log=prev.get('log'))
        raise
if __name__=='__main__':main()
