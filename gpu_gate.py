"""Check the one GPU explicitly assigned by the operator."""
import subprocess

def query(args):
    return subprocess.check_output(['nvidia-smi',*args],text=True,timeout=10).strip()

def check(index, prior=None):
    fields='uuid,memory.used,utilization.gpu,temperature.gpu,compute_mode'
    uid,used,util,temp,mode=map(str.strip,query(['-i',str(index),'--query-gpu='+fields,'--format=csv,noheader,nounits']).split(','))
    if int(used)>80 or int(util)>0 or not 5<int(temp)<75 or mode!='Default':return None
    if prior and uid!=prior['gpu_uuid']:return None
    if query(['-i',str(index),'--query-compute-apps=pid','--format=csv,noheader,nounits']):return None
    return {'gpu_uuid':uid}
