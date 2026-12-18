import csv,hashlib,math,os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from vital_head import WaveformHRHead
from score import save_csv

JOINT=Path('arm').read_text().strip()=='joint'
def fingerprint(model):
    h=hashlib.sha256()
    for key,v in model.state_dict().items():
        h.update(key.encode())
        h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()

def gradient(loss,model):
    params=[p for p in model.parameters() if p.requires_grad]
    parts=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return torch.cat([g.flatten() if g is not None else torch.zeros_like(p).flatten() for p,g in zip(params,parts)])

def load_labels():
    with open('train_hr.csv') as f:
        return {(r['record'],int(r['start'])):float(r['bpm']) for r in csv.DictReader(f)}

class Objectives:
    def __init__(self,cfg,dl):
        super().__init__(cfg,dl)
        self.init_hash=fingerprint(self.model.module)
        self.held={}
        self.head=None
        self.dropout_state=None
        if JOINT:
            self.targets=load_labels()
            assert len(self.targets)==10315
            # VITAL allocates frames-1 inputs. Here FP returns 160 points after last-frame padding.
            with torch.random.fork_rng(devices=[0]):
                self.head=WaveformHRHead(frames=161,hidden_dim=256).to(self.device)
                torch.cuda.manual_seed(101)
                self.dropout_state=torch.cuda.get_rng_state()
            self.optimizer=torch.optim.Adam([*self.model.parameters(),*self.head.parameters()],lr=cfg.TRAIN.LR)
            self.scheduler=torch.optim.lr_scheduler.OneCycleLR(self.optimizer,max_lr=cfg.TRAIN.LR,
                       epochs=cfg.TRAIN.EPOCHS,steps_per_epoch=self.num_train_batches)
    def begin_epoch(self,e):
        if JOINT: self.head.train()
        self.samples=[]
        self.loss_rows=[]
        self.diagnostics=[]
        self.held={}
    def objective(self,e,i,batch,raw,wave):
        keys=list(zip(batch[2],batch[3].tolist()))
        assert raw.shape==(len(keys),160) and len(keys)>1
        self.samples.extend(keys)
        row=dict(epoch=e,step=i,n=len(keys),lr=self.optimizer.param_groups[0]['lr'],wave=wave.item())
        total=wave
        if JOINT:
            target=raw.new_tensor([self.targets[k] for k in keys])
            # Keep the encoder dropout RNG stream identical to the no-head arm.
            with torch.random.fork_rng(devices=[0]):
                torch.cuda.set_rng_state(self.dropout_state)
                pred=self.head(raw)
                self.dropout_state=torch.cuda.get_rng_state()
            assert pred.shape==target.shape
            mse=F.mse_loss(pred,target)
            smooth=F.smooth_l1_loss(pred,target,beta=10.0)
            hr=mse+smooth
            weighted=0.01*hr
            total=wave+weighted
            row.update(hr_mse=mse.item(),hr_smooth=smooth.item(),hr=hr.item(),hr_weighted=weighted.item(),
                       train_clip_mae=(target-pred).detach().abs().mean().item())
            if i==1 or i%100==0:
                gw=gradient(wave,self.model)
                gh=gradient(weighted,self.model)
                nw,nh=gw.norm().item(),gh.norm().item()
                cos=F.cosine_similarity(gw,gh,dim=0).item()
                assert np.isfinite([nw,nh,cos]).all()
                if self.probe and i==1: assert nw>0 and nh>0
                self.diagnostics.append(dict(epoch=e,step=i,wave_norm=nw,hr_weighted_norm=nh,cos=cos))
        row['total']=total.item()
        assert np.isfinite(list(row.values())).all()
        self.loss_rows.append(row)
        return total
    def report_train(self,e,loss):
        assert len(self.samples)==len(set(self.samples))==10315
        assert set(self.samples)==self.train_keys
        assert len(self.loss_rows)==2579
        order=hashlib.sha256(repr(self.samples).encode()).hexdigest()
        summary=dict(initial_sha256=self.init_hash,order_sha256=order)
        keys=list(self.loss_rows[0])[4:]
        for k in keys:summary[k]=float(np.mean([row[k] for row in self.loss_rows]))
        assert abs(summary['total']-loss)<1e-6
        if JOINT:
            assert np.isclose(loss,summary['wave']+.01*summary['hr'])
            assert np.isclose(summary['hr'],summary['hr_mse']+summary['hr_smooth'])
            save_csv(Path(f'losses/grad_{e:03d}.csv'),self.diagnostics)
            values=self.diagnostics
            summary.update(grad_cos_mean=float(np.mean([r['cos'] for r in values])),
                 grad_opposed=float(np.mean([r['cos']<0 for r in values])),
                 grad_ratio_median=float(np.median([r['hr_weighted_norm']/max(1e-12,r['wave_norm']) for r in values])))
        save_csv(Path(f'losses/batches_{e:03d}.csv'),self.loss_rows)
        return summary
    def collect_head(self,raw,batch):
        if not JOINT:return
        self.head.eval()
        head=self.head(raw).cpu().tolist()
        for key,s,y in zip(batch[2],batch[3].tolist(),head):
            assert math.isfinite(y) and (key,s) not in self.held
            self.held[key,s]=y
    def report_head(self,out):
        if not JOINT:return {}
        assert set(self.held)==set(self.test_ds.items)
        with (out/'recordings.csv').open() as f: rows=list(csv.DictReader(f))
        detail=[];clips=[]
        for r in rows:
            key=r['record']
            pred=[]
            for start in self.test_ds.records[key]['starts']:
                x=self.held[key,start]
                clips.append(dict(record=key,start=start,bpm=x))
                pred.append(x)
            ref=float(r['hr_true'])
            value=float(np.mean(pred))
            detail.append(dict(record=key,hr_true=ref,head_pred=value,abs_error=abs(ref-value)))
        save_csv(out/'head_clips.csv',clips)
        save_csv(out/'head_recordings.csv',detail)
        y,x=np.array([(r['hr_true'],r['head_pred']) for r in detail]).T
        return dict(head_mae=float(np.abs(x-y).mean()),head_rmse=float(np.mean((x-y)**2)**.5),
                    head_r=float(np.corrcoef(x,y)[0,1]) if x.std()>0 else None)
