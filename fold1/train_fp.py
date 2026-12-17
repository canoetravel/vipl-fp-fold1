"""VIPL-HR Fold 1. Keep the native60 FP trainer objectives, seed and schedules."""
from __future__ import annotations
import argparse,fcntl,json,math,os,random,re,sys,time
from collections import defaultdict
from pathlib import Path
from accelerate import Accelerator
from accelerate.utils import broadcast_object_list
from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader,Sampler
from vipl_inputs import ROOT,AUTHOR,TOOLBOX_COMMIT,ORDER,TARGET,N,sha,reference,read,once_json,inspect,Windows
from transformers import set_seed

MODEL_SHA={"FactorizePhys.py":"48c4f4dc0d7d117f7426f7ff09d7821081e34377737416a38361672d17672eb7",
           "FSAM.py":"1958265980756ab79a9e4154599ae118533c6dc7e3013458c88429fb9a273662"}
SOURCE_RELEASE="https://github.com/XiaoYANG274/VITAL/tree/"+AUTHOR
WAVE_EPOCHS=10 # Explicit reconstruction; the authors do not release their initial waveform schedule.
ADAPT_EPOCHS=200
SEED=42
BATCH=16
WORLD=2
CFG={"release":SOURCE_RELEASE,"author":AUTHOR,"toolbox":TOOLBOX_COMMIT,"published_hr_epochs":ADAPT_EPOCHS,
     "waveform_epochs_reconstructed":WAVE_EPOCHS,"waveform_peak_lr_reconstructed":1e-3,"hr_peak_lr":1e-4,
     "wd":1e-4,"warmup":.1,"workers":4,"precision":"bf16","max_grad_norm":1.0,
     "seed":SEED,"effective_batch":BATCH*WORLD,"world":WORLD,"batch_per_rank":BATCH,
     "scheduler":"OneCycleLR per step, before Accelerate sharding like released trainer",
     "frame_shape":[N,72,72,3],"hr_head_hidden":256,"hr_weight":.01,"hr_smooth_l1_beta":10.0,
     "dropout":.1,"fsam":True,"heldout":TARGET,"sources":list(ORDER)}

def model(device):
    root=reference()/"repro_assets_r1/rppg_toolbox"
    p=root/"neural_methods/model/FactorizePhys"
    if any(sha(p/n)!=h for n,h in MODEL_SHA.items()):raise RuntimeError("Official FactorizePhys assets changed")
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    from neural_methods.model.FactorizePhys.FactorizePhys import FactorizePhys,model_config
    cfg=dict(model_config,MD_FSAM=True,MD_RESIDUAL=True,MD_INFERENCE=True,frames=N)
    return FactorizePhys(frames=N,md_config=cfg,in_channels=3,dropout=.1,device=device).to(device)

class WaveformHRHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(N-1,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,1))
    def forward(self,wave):
        return self.net(wave).squeeze(-1)
def neg_pearson(a,b):
    a=a-a.mean(dim=-1,keepdim=True)
    b=b-b.mean(dim=-1,keepdim=True)
    den=(a.square().sum(dim=-1)*b.square().sum(dim=-1)+1e-8).sqrt().clamp_min(1e-8)
    return (1.0-(a*b).sum(dim=-1)/den).mean()

class Balance(Sampler):
    # The underrepresented sources are sampled with replacement using the published sampler seed and order.
    def __init__(self,rows):
        grouped=defaultdict(list)
        for j,x in enumerate(rows):grouped[ORDER.index(x.domain)].append(j)
        self.groups=dict(sorted(grouped.items()))
        self.largest=max(map(len,self.groups.values()))
        self.epoch=0
    def __len__(self):return self.largest*len(self.groups)
    def __iter__(self):
        rng=random.Random(SEED+self.epoch)
        order=[]
        for a in self.groups.values():
            order.extend(rng.sample(a,self.largest) if len(a)>=self.largest else [a[rng.randrange(len(a))] for _ in range(self.largest)])
        rng.shuffle(order)
        return iter(order)

def strict_export_file(file,module,path):
    state=load_file(str(file),device="cpu")
    expected=module.state_dict()
    if set(state)!=set(expected):
        raise ValueError("Checkpoint names disagree with the official module")
    for k,v in state.items():
        if (v.shape,v.dtype)!=(expected[k].shape,expected[k].dtype) or not torch.isfinite(v).all():
            raise ValueError("Checkpoint shape, dtype or finiteness disagrees")
    module.load_state_dict(state,strict=True)
    torch.save(state,path)
    readback=torch.load(path,map_location="cpu",weights_only=True)
    if set(readback)!=set(state) or not all(torch.equal(v,readback[k]) for k,v in state.items()):
        raise ValueError("Checkpoint round-trip changed tensors")
    return {"sha256":sha(path),"n_tensors":len(state),"snapshot_sha256":sha(file)}

def export_finished(d,phase,epochs,audit,rd):
    state=d/f"epoch-{epochs:03d}"
    header=read(state/"commit.json")
    if header["epoch"]!=epochs or header["phase"]!=phase or header["source_fingerprint"]!=audit["source_fingerprint"]:
        raise ValueError("Final checkpoint does not match registered held-out run")
    if sha(state/"model.safetensors")!=header["files"]["model.safetensors"]:
        raise ValueError("Final checkpoint changed since committed")
    p=d/"final"
    if p.exists():raise FileExistsError(p)
    tmp=d/f".final-{os.getpid()}"
    tmp.mkdir()
    e=model(torch.device("cpu"))
    # The upstream CUDA move makes this scalar a plain Tensor rather than a registered Parameter.
    bias=e.rppg_head._parameters.get("bias1")
    if not isinstance(bias,nn.Parameter) or bias.ndim!=0 or bias.item()!=1.:
        raise ValueError("The upstream CPU-vs-CUDA state schema changed")
    del e.rppg_head._parameters["bias1"]
    e.rppg_head.bias1=bias.detach()
    proof={"encoder.pt":strict_export_file(state/"model.safetensors",e,tmp/"encoder.pt")}
    if phase=="adapt":
        if sha(state/"model_1.safetensors")!=header["files"]["model_1.safetensors"]:raise ValueError("Final HR head changed")
        proof["hr_head.pt"]=strict_export_file(state/"model_1.safetensors",WaveformHRHead(),tmp/"hr_head.pt")
    out={"source_order":list(ORDER),"heldout":TARGET,"source_fingerprint":audit["source_fingerprint"],
         "phase":phase,"objective":"waveform" if phase=="wave" else "waveform_and_heart_rate",
         "epoch":epochs,"run_info_sha256":sha(d/"run_info.json"),"snapshot_commit_sha256":sha(state/"commit.json"),
         "initialization":rd["initialization"],"exports":proof,"test_read":False,"author_revision":AUTHOR}
    once_json(tmp/"provenance.json",out)
    tmp.rename(p)
    print("VIPL_F1_FIXED_FINAL",str(p),json.dumps(out,ensure_ascii=False),flush=True)

def check_init(audit):
    d=ROOT/"runs/wave/final"
    p=read(d/"provenance.json")
    if (p["source_order"],p["heldout"],p["source_fingerprint"],p["epoch"],p["phase"],p["objective"],p["initialization"],p["test_read"])!=(
      list(ORDER),TARGET,audit["source_fingerprint"],WAVE_EPOCHS,"wave","waveform","random_scratch",False):
        raise ValueError("Not a verified fresh VIPL_F1-only waveform initializer")
    w=d/"encoder.pt"
    if w.is_symlink() or sha(w)!=p["exports"]["encoder.pt"]["sha256"]:raise ValueError("VIPL_F1 initializer SHA changed")
    return w,{"kind":"own_vipl_folds_2_3_4_5_waveform","checkpoint_sha256":sha(w),"provenance_sha256":sha(d/"provenance.json")}

def train(phase,resume):
    provided=json.loads(os.environ["VITAL_VIPL_F1_GPU_SELECTION"])
    mask=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(mask)!=WORLD or len(set(mask))!=WORLD or [a["uuid"] for a in provided]!=mask or not all(re.fullmatch(r"GPU-[0-9a-fA-F-]+",g) for g in mask):
        raise RuntimeError("Only a verified distinct UUID doublet can start this FP")
    acc=Accelerator(mixed_precision="bf16",gradient_accumulation_steps=1)
    if acc.num_processes!=WORLD or torch.cuda.device_count()!=WORLD or acc.device.type!="cuda" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The official two-rank BF16 setup is not in effect")
    rows,audit=inspect()
    probe=phase=="probe"
    wave=phase=="wave"
    epochs=WAVE_EPOCHS if wave else ADAPT_EPOCHS
    if not (probe or wave):init,init_info=check_init(audit)
    else:init,init_info=None,"random_scratch"
    d=ROOT/"runs"/phase
    identity={"settings":CFG,"phase":phase,"source_hash":audit["source_fingerprint"],
              "input_audit":audit,"initialization":init_info,"manifest_kind":"frozen_source_only",
              "trainer_sha256":sha(Path(__file__)),"loader_sha256":sha(ROOT/"vipl_inputs.py")}
    if not probe and acc.is_main_process:
        d.mkdir(parents=True,exist_ok=True)
        if d.resolve()!=d or (d/"final").exists():raise RuntimeError("Duplicate or escaped run path")
        lock=(d/"train.lock").open("a")
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if resume:
            if read(d/"run_info.json")!=identity:raise ValueError("Resume input, settings or code drift detected")
        else:
            if (d/"run_info.json").exists():raise FileExistsError("Use explicitly verified resume for an existing run")
            once_json(d/"run_info.json",identity)
    acc.wait_for_everyone()
    set_seed(SEED)
    sampler=Balance(rows)
    loader=DataLoader(Windows(rows),batch_size=BATCH,sampler=sampler,num_workers=4,pin_memory=True,persistent_workers=True)
    logic_per_epoch=len(loader)
    m=model(acc.device)
    if init is not None:m.load_state_dict(torch.load(init,map_location="cpu",weights_only=True),strict=True)
    h=None if wave else WaveformHRHead().to(acc.device)
    pars=list(m.parameters())+(list(h.parameters()) if h is not None else [])
    peak=1e-3 if wave else 1e-4
    opt=torch.optim.AdamW(pars,lr=peak,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=peak,epochs=epochs,steps_per_epoch=logic_per_epoch,pct_start=.1)
    if h is None:m,opt,sched,loader=acc.prepare(m,opt,sched,loader)
    else:m,h,opt,sched,loader=acc.prepare(m,h,opt,sched,loader)
    # Recalculate loader sizes from the verified single-domain fold. Accelerate pads the last rank.
    if len(rows)!=37816 or len(sampler)!=len(rows) or logic_per_epoch!=math.ceil(len(rows)/BATCH) or len(loader)!=math.ceil(logic_per_epoch/WORLD):
        raise ValueError("Unexpected Fold 1 sizes")
    if (logic_per_epoch,len(loader))!=(2364,1182):raise RuntimeError("Schedule length changed")
    logical=getattr(sched,"scheduler",sched)
    start=1
    if resume and any(d.glob("epoch-???/commit.json")):
        existing=sorted(x for x in d.glob("epoch-*") if x.is_dir() and re.fullmatch(r"epoch-\d{3}",x.name))
        state=existing[-1]
        receipt=read(state/"commit.json")
        if receipt["phase"]!=phase or receipt["source_fingerprint"]!=audit["source_fingerprint"] or any(sha(state/f)!=v for f,v in receipt["files"].items()):
            raise ValueError("Partial or different checkpoint cannot be resumed")
        acc.load_state(str(state))
        if logical.last_epoch!=receipt["scheduler_steps"]:raise ValueError("Scheduler continuation changed")
        start=int(receipt["epoch"])+1
        if hasattr(loader,"iteration"):loader.iteration=start-1
    epoch_id=[str(time.time_ns()) if acc.is_main_process else None]
    broadcast_object_list(epoch_id)
    acc.print("START_VIPL_F1_FP",phase,"heldout",TARGET,"train_sets",ORDER,"epochs",epochs,"source",audit["source_fingerprint"],
              "optimizer_batches_per_rank",len(loader),"logical_batches",logic_per_epoch,"init",init_info,"probe_only",probe,flush=True)
    for epoch in range(start,epochs+1):
        sampler.epoch=epoch
        if hasattr(loader,"set_epoch"):loader.set_epoch(epoch)
        m.train()
        if h is not None:h.train()
        s=time.monotonic()
        total=torch.zeros(4,dtype=torch.float64,device=acc.device)
        for j,(v,w,t) in enumerate(loader,1):
            if tuple(v.shape[1:])!=(3,N,72,72) or w.shape[-1]!=N-1:raise ValueError("Actual input tensor geometry differs")
            v=v.float().div_(255.)
            output=m(v)
            p=output[0] if isinstance(output,(tuple,list)) else output
            w=w.to(dtype=p.dtype)
            ploss=neg_pearson(p,w)
            if h is None:
                hloss=torch.zeros_like(ploss)
            else:
                pred=h(p)
                t=t.to(dtype=pred.dtype)
                hloss=F.mse_loss(pred,t)+F.smooth_l1_loss(pred,t,beta=10.0)
            loss=ploss+.01*hloss
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite FP loss")
            acc.backward(loss)
            acc.clip_grad_norm_(pars,1.)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            total[:3]+=torch.stack([loss.detach(),ploss.detach(),hloss.detach()]).double()*len(v)
            total[3]+=len(v)
            if j%10==0 or j<=2:acc.print("VIPL_F1_FP_STEP",phase,epoch,j,float(loss.detach()),round(time.monotonic()-s,2),flush=True)
            if probe and j==2:
                rec={"two_ranks":acc.num_processes,"cuda_bf16":True,"real_source_fingerprint":audit["source_fingerprint"],
                     "steps_per_rank":2,"logical_scheduler_steps":int(logical.last_epoch),"mask":mask,"weights_saved":False,
                     "dtype_after_accelerator":str(p.dtype),"peak_cuda_mib":round(torch.cuda.max_memory_allocated()/2**20,1)}
                acc.wait_for_everyone()
                acc.print("VIPL_F1_BF16_PREFLIGHT_PASS",json.dumps(rec),flush=True)
                return
        total=acc.reduce(total,reduction="sum")
        n=int(total[3])
        if n!=len(loader)*BATCH*WORLD:raise ValueError("Physical sampler draw count differs")
        if int(logical.last_epoch)!=epoch*logic_per_epoch:raise ValueError("Unexpected scheduler clock")
        result={"epoch":epoch,"phase":phase,"clips_in_epoch":n,"distinct_training_windows":len(rows),"updates_per_rank":len(loader),"ddp_padding":n-len(rows),"losses":[float(x/n) for x in total[:3]],
                "seconds":time.monotonic()-s,"lr":opt.param_groups[0]["lr"],"scheduler_steps":int(logical.last_epoch),
                "source_fingerprint":audit["source_fingerprint"]}
        if acc.is_main_process:
            record=d/f"epoch_{epoch:03d}.json"
            if resume and record.exists():record=d/f"resumed_{epoch_id[0]}_epoch_{epoch:03d}.json"
            once_json(record,result)
            print("VIPL_F1_FP_EPOCH",json.dumps(result),flush=True)
        if epoch==1 or epoch%5==0 or epoch==epochs:
            tmp=d/f".checkpoint-{epoch:03d}-{epoch_id[0]}"
            if acc.is_main_process:tmp.mkdir()
            acc.wait_for_everyone()
            acc.save_state(str(tmp),safe_serialization=True)
            acc.wait_for_everyone()
            if acc.is_main_process:
                files={f.name:sha(f) for f in sorted(tmp.iterdir()) if f.is_file()}
                if "model.safetensors" not in files or "scheduler.bin" not in files or (not wave and "model_1.safetensors" not in files):
                    raise ValueError("Incomplete distributed save")
                once_json(tmp/"commit.json",{**result,"files":files})
                tmp.rename(d/f"epoch-{epoch:03d}")
            acc.wait_for_everyone()
    if acc.is_main_process:export_finished(d,phase,epochs,audit,identity)
    acc.wait_for_everyone()
    if acc.is_main_process:lock.close()

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("probe","wave","adapt"))
    ap.add_argument("--resume",action="store_true")
    a=ap.parse_args()
    if a.resume and a.phase=="probe":raise ValueError("The disposable GPU preflight is not resumed")
    train(a.phase,a.resume)
    if torch.distributed.is_initialized():torch.distributed.destroy_process_group()

