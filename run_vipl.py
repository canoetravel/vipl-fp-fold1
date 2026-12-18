import os,sys,time,math,json,random,hashlib,copy
from pathlib import Path
from types import SimpleNamespace as NS
from gpu_gate import check,query
import numpy as np
import torch
from trainer_vipl import FactorizePhysTrainer
from vipl_data import VIPL,Batches
from score import metrics,save_csv
from evaluation.post_process import calculate_metric_per_video

def dump(path,obj):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def log(phase,**kw):
    d=dict(time=time.strftime('%Y-%m-%d %H:%M:%S %z'),pid=os.getpid(),gpu=int(os.environ['PHYSICAL_GPU']),
           phase=phase,**kw)
    print(json.dumps(d),flush=True)
    dump('status.json',d)

def seed():
    torch.manual_seed(100)
    torch.cuda.manual_seed(100)
    np.random.seed(100)
    random.seed(100)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False

fp=NS(FRAME_NUM=160,CHANNELS=3,TYPE='Standard',MD_FSAM=True,MD_TYPE='NMF',MD_TRANSFORM='T_KAB',MD_S=1,
      MD_R=1,MD_STEPS=3,MD_INFERENCE=True,MD_RESIDUAL=True)
cfg=NS(TOOLBOX_MODE='train_and_test',DEVICE='cuda:0',NUM_OF_GPU_TRAIN=1,
       TRAIN=NS(EPOCHS=100,BATCH_SIZE=4,LR=.001,MODEL_FILE_NAME='fp',PLOT_LOSSES_AND_LR=False),
       MODEL=NS(MODEL_DIR='checkpoints',DROP_RATE=.1,FactorizePhys=fp),
       TEST=NS(USE_LAST_EPOCH=True,OUTPUT_SAVE_DIR=''))
settings=dict(config=json.loads(json.dumps(cfg,default=vars)),seed=100,init='random',torch=torch.__version__,
              input='HDF5 RGB raw 64 -> 72 (bilinear align_corners=False), 30Hz',frames=160,step=160,
              split='train 2-5 / test 1',target='ecg_data standardized over recording, then trainer batch norm',
              testing='every epoch, ordered non-overlapping concatenation then FFT per recording, diff_flag=False, fs=30',
              manifest=Path('manifest.sha256').read_text().split()[0],optimizer='Adam + OneCycleLR',loss='Neg_Pearson dim=0')
def others():
    ids=query(['-i',os.environ['PHYSICAL_GPU'],'--query-compute-apps=pid','--format=csv,noheader,nounits'])
    return set(ids.split())-{str(os.getpid())}

from objectives import Objectives, JOINT, fingerprint
settings.update(arm='joint' if JOINT else 'wave',hr_weight=.01 if JOINT else 0,
                hr_target='FFT of aligned 160-point training waveform' if JOINT else None,
                hr_sha256=Path('train_hr.sha256').read_text().split()[0] if JOINT else None,
                loss='Neg_Pearson dim=0 + 0.01*(MSE+SmoothL1 beta10)' if JOINT else 'Neg_Pearson dim=0')
class Experiment(Objectives,FactorizePhysTrainer):
    start_epoch=0
    probe=False
    def check_step(self,e,i,loss):
        if not math.isfinite(loss): raise FloatingPointError((e,i,loss))
        if i==1: self.t0=time.monotonic()
        if i in (1,10,50) or i%100==0 or i==self.num_train_batches:
            grad=torch.linalg.vector_norm(torch.stack([p.grad.detach().norm() for p in self.model.parameters() if p.grad is not None])).item()
            assert math.isfinite(grad)
            if i==1: assert grad>0
            if others(): raise RuntimeError('GPU now shared, stopping our worker')
            log('probe' if self.probe else 'training',epoch=e,step=i,batches=self.num_train_batches,loss=loss,
                parts=self.loss_rows[-1],grad=grad,lr=self.scheduler.get_last_lr()[0],elapsed=round(time.monotonic()-self.t0,2))
    def on_epoch(self,e,loss,dl):
        if self.probe: return
        assert self.scheduler.last_epoch==e*len(dl['train'])
        path=Path(f'checkpoints/epoch_{e:03d}.pt')
        assert not path.exists()
        tmp=path.with_suffix('.tmp')
        self.loss_summary=self.report_train(e,loss)
        dump(f'losses/epoch_{e:03d}.json',self.loss_summary)
        log('train_complete',epoch=e,**self.loss_summary)
        torch.save(dict(epoch=e,loss=loss,settings=settings,parts=self.loss_summary,
                        hr_head=self.head.state_dict() if JOINT else None,head_rng=self.dropout_state,
                        model=self.model.module.state_dict(),optimizer=self.optimizer.state_dict(),
                        scheduler=self.scheduler.state_dict(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                        generator=self.g.get_state(),numpy=np.random.get_state(),python=random.getstate()),tmp)
        tmp.replace(path)
        self.evaluate(e,loss,dl)
    def evaluate(self,e,loss,dl):
        self.held={}
        log('test_inference',epoch=e)
        with torch.random.fork_rng(devices=[0]):
            pred,truth=self.test(dl)
        out=Path(f'evaluation_out/epoch_{e:03d}')
        log('test_scoring',epoch=e)
        m=metrics(pred,truth,self.test_ds.records,out,lambda i:log('test_scoring',epoch=e,scored=i))
        result=dict(epoch=e,train_loss=loss,**m,**self.report_head(out),**self.loss_summary)
        dump(out/'metrics.json',result)
        log('evaluated',**result)
        trend(e)

def trend(n):
    if n:
        rows=[json.loads(Path(f'evaluation_out/epoch_{e:03d}/metrics.json').read_text()) for e in range(1,n+1)]
        save_csv(Path('trend.csv'),rows)

def probe(train):
    seed()
    # Exercise a full batch and a three-window final batch, then one complete training video.
    sub=torch.utils.data.Subset(train,[0,15,30,45,60,75,90])
    key=next(iter(train.records))
    rec=train.records[key]
    assert rec['fold']!=1
    dl=dict(train=Batches(sub,False,None,0),
            test=Batches(torch.utils.data.Subset(train,range(len(rec['starts']))),False,None,0))
    model=Experiment(cfg,dl)
    model.probe=True
    model.max_epoch_num=1
    w=next(model.model.parameters()).detach().clone()
    if JOINT: before=fingerprint(model.head)
    model.train(dl)
    if JOINT:
        assert fingerprint(model.head)!=before
        assert all(np.isclose(r['total'],r['wave']+.01*r['hr']) for r in model.loss_rows)
        print("probe gradient",model.diagnostics)
    assert not torch.equal(w,next(model.model.parameters()).detach())
    p,t=model.test(dl)
    if JOINT: assert len(model.held)==len(rec["starts"])
    result=metrics(p,t,{key:rec})
    x=np.sin(2*np.pi*1.25*np.arange(960)/30)
    gt,pr,*_=calculate_metric_per_video(x,x,fs=30,diff_flag=False,hr_method='FFT')
    assert gt==pr and abs(gt-75)<1
    assert not others()
    log('preflight_pass',train_record=key,synthetic_bpm=float(pr),probe_metrics=result)
    dump('preflight.json',dict(train_record=key,synthetic_bpm=float(pr),two_updates=True,fold=rec['fold'],result=result))

def run():
    i=int(os.environ['PHYSICAL_GPU'])
    assert i==int(os.environ['FP_GPU']) and check(i,{'gpu_uuid':os.environ['CUDA_VISIBLE_DEVICES']})
    assert torch.cuda.device_count()==1
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    assert not others()
    assert JOINT and Path('logs/parity.ok').is_file()
    train=VIPL()
    test=VIPL(True)
    assert len(train)==10315 and len(test)==2595
    assert {x['subject'] for x in train.records.values()}.isdisjoint(x['subject'] for x in test.records.values())
    dump('settings.json',settings)
    probe(train)
    torch.cuda.empty_cache()
    if '--probe' in sys.argv: return
    seed()
    g=torch.Generator().manual_seed(100)
    dl=dict(train=Batches(train,True,g,4),test=Batches(test,False,torch.Generator().manual_seed(100),3))
    exp=Experiment(cfg,dl)
    assert exp.init_hash=='40fa8a06c4ea78a0b11ac72e82aac0c2b417b4b518d660974714407159aafd8d'
    exp.train_keys=set(train.items)
    if JOINT:assert exp.train_keys==set(exp.targets)
    exp.g=g
    exp.test_ds=test
    assert len(dl['train'])==2579 and exp.scheduler.total_steps==257900
    paths=sorted(Path('checkpoints').glob('epoch_*.pt'))
    if paths:
        state=torch.load(paths[-1],map_location='cpu',weights_only=False)
        assert state['settings']==settings
        e=exp.start_epoch=state['epoch']
        assert e==len(paths)
        exp.model.module.load_state_dict(state['model'],strict=True)
        exp.loss_summary=state['parts']
        if JOINT:
            exp.head.load_state_dict(state['hr_head'])
            exp.dropout_state=state['head_rng']
        exp.optimizer.load_state_dict(state['optimizer'])
        exp.scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['cpu'])
        torch.cuda.set_rng_state(state['cuda'])
        g.set_state(state['generator'])
        np.random.set_state(state['numpy'])
        random.setstate(state['python'])
        if not Path(f'evaluation_out/epoch_{e:03d}/metrics.json').exists(): exp.evaluate(e,state['loss'],dl)
        trend(e)
    else:
        log('fresh_start',init='random',seed=100,steps=exp.scheduler.total_steps)
    if not paths:dump('initial.json',dict(encoder=exp.init_hash,seed=100))
    exp.train(dl)
    trend(100)
    log('completed',epochs=100)

if __name__=='__main__':
    try: run()
    except BaseException as ex:
        log('failed',error=str(ex))
        raise
