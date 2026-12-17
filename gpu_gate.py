"""Check that a physical RTX 3090 is idle before opening a CUDA context."""
import csv
import subprocess as sp

def query(args):
    return sp.run(['nvidia-smi',*args],check=True,stdout=sp.PIPE,stderr=sp.PIPE,text=True,timeout=10).stdout.strip()
def cards():
    rows={}
    keys='index,uuid,memory.total,memory.used,utilization.gpu,temperature.gpu,name,compute_mode'
    for r in csv.reader(query(['--query-gpu='+keys,'--format=csv,noheader,nounits']).splitlines()):
        a=[s.strip() for s in r]
        if len(a)!=8 or not a[0].isdigit():continue
        try: rows[int(a[0])]={'gpu_uuid':a[1],'total_mib':int(a[2]),'used_mib':int(a[3]),'util':int(a[4]),'temp':int(a[5]),'model':a[6],'mode':a[7]}
        except ValueError:continue
    return rows
def check(index, prior=None):
    g=cards().get(index)
    if g is None or g['used_mib']>80 or g['util'] or not 5<g['temp']<75 or g['mode']!='Default' or 'RTX 3090' not in g['model']:
        return None
    if prior and g['gpu_uuid']!=prior['gpu_uuid']:return None
    live=query(['-i',str(index),'--query-compute-apps=pid','--format=csv,noheader,nounits'])
    if live:return None
    return g
