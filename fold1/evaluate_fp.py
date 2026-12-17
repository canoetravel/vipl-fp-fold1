"""Run one ordered Fold 1 evaluation after the fixed 200th epoch, using VITAL's metric implementation."""
import json, os, sys, time
import torch
from torch.utils.data import DataLoader
from transformers import set_seed
from vipl_inputs import ROOT, PINS, _scan, Windows, once_json, read, sha
from train_fp import model, WaveformHRHead, check_init
from pathlib import Path
AUTHOR_ROOT=Path(os.environ['VITAL_AUTHOR_ROOT']).expanduser().resolve()
assert sha(AUTHOR_ROOT/'vital/metrics.py')=='48250a76e3ad7c7742e6e39d638cf583bac14c9cc308d9432d07bb9b29bd87ed'
sys.path.insert(0,str(AUTHOR_ROOT))
from vital.metrics import regression_metrics

@torch.inference_mode()
def main():
    d=ROOT/'runs/adapt/final'
    pv=read(d/'provenance.json')
    assert pv['source_fingerprint']==PINS['train'] and pv['phase']=='adapt' and pv['epoch']==200 and pv['test_read'] is False
    assert pv['initialization']==check_init({'source_fingerprint':PINS['train']})[1]
    for f in ('encoder.pt','hr_head.pt'):
        assert sha(d/f)==pv['exports'][f]['sha256']
    rows,test=_scan('test')
    assert len(rows)==9781 and test['subjects']==21
    assert torch.cuda.device_count()==1
    set_seed(42)
    device=torch.device('cuda:0')
    encoder=model(device)
    encoder.load_state_dict(torch.load(d/'encoder.pt',map_location='cpu',weights_only=True),strict=True)
    head=WaveformHRHead().to(device)
    head.load_state_dict(torch.load(d/'hr_head.pt',map_location='cpu',weights_only=True),strict=True)
    encoder.eval()
    head.eval()
    loader=DataLoader(Windows(rows),batch_size=1,num_workers=4,shuffle=False,pin_memory=True)
    predictions=[]
    truth=[]
    results=[]
    for i,(v,w,t) in enumerate(loader):
        item=rows[i]
        out=encoder(v.to(device,non_blocking=True,dtype=torch.float32).div_(255.0))
        pred=head(out[0] if isinstance(out,(tuple,list)) else out).float().item()
        gt=float(t.item())
        assert gt==item.hr and abs(pred)<float('inf')
        predictions.append(pred)
        truth.append(gt)
        results.append(dict(sample_id='VIPL/'+item.recording+f'/{item.start:06d}',pred_hr=pred,gt_hr=gt,abs_err=abs(pred-gt)))
        if (i+1)%1000==0:print('EVAL',i+1,flush=True)
    assert len(results)==len({t['sample_id'] for t in results})==9781
    metrics=regression_metrics(predictions,truth)
    metrics.update(total=len(results),parse_failures=0)
    assert metrics['n']==9781
    dest=ROOT/'evaluation'
    dest.mkdir(exist_ok=True)
    f=dest/'factorizephys_VIPL_fold1.json'
    proof={'dataset':test,'split':'VIPL-HR fold1 held out','batch_size':1,'seed':42,
           'fixed_adaptation_epoch':200,'precision':'fp32','model_provenance_sha256':sha(d/'provenance.json'),
           'author_metrics_sha256':sha(AUTHOR_ROOT/'vital/metrics.py'),'level':'window'}
    once_json(f,dict(metrics=metrics,results=results,proof=proof))
    once_json(dest/'metrics.json',dict(metrics=metrics,details_sha256=sha(f),proof=proof))
    print('FINAL_TEST',json.dumps(metrics),flush=True)
if __name__=='__main__':main()
