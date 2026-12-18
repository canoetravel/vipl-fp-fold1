"""Plot finished epochs only. Training is independent of plotting."""
import os, csv, sys, time, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator

def read(p):
    with p.open() as f: return list(csv.DictReader(f))

def audit(d,row):
    e=int(row['epoch'])
    ep=d/f'evaluation_out/epoch_{e:03d}'
    m=json.loads((ep/'metrics.json').read_text())
    assert e==m['epoch'] and m['n_recordings']==471
    assert (d/f'checkpoints/epoch_{e:03d}.pt').stat().st_size>0
    records=read(ep/'recordings.csv')
    clips=read(ep/'head_clips.csv')
    assert len(records)==471 and len(clips)==2595 and sum(int(r['n_windows']) for r in records)==2595
    ref=np.array([float(r['hr_true']) for r in records])
    est=np.array([float(r['hr_pred']) for r in records])
    groups={}
    for c in clips:groups.setdefault(c['record'],[]).append(float(c['bpm']))
    assert len(groups)==471
    head=np.array([np.mean(groups[r['record']]) for r in records])
    for x,p in [(est,''),(head,'head_')]:
        results=[np.abs(x-ref).mean(),np.sqrt(np.mean((x-ref)**2)),np.corrcoef(x,ref)[0,1]]
        for k,v in zip(['mae','rmse','r'],results):
            if k=='r' and m[p+k] is None:continue
            assert abs(m[p+k]-v)<1e-9 and abs(float(row[p+k])-v)<1e-9
    assert np.isclose(float(row['wave'])+.01*float(row['hr']),float(row['total']))
    print('PASS',e,'FFT',row['mae'],'head',row['head_mae'],flush=True)

def draw(rows,stem,plan):
    def font(sz,bold=False):
        path='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc'
        return FontProperties(fname=path if Path(path).exists() else None,size=sz)
    n=len(rows)
    assert [int(r['epoch']) for r in rows]==list(range(1,n+1)) and n<=plan
    fig=plt.figure(figsize=(11,6),dpi=150,facecolor='white')
    ax=fig.add_axes([.087,.205,.87,.565])
    fig.text(.055,.892,f'联合 FP 的心率误差随训练轮次的变化',fontproperties=font(18,True),color='#14191d')
    fig.text(.95,.895,f'已测 {n} / {plan} 轮',ha='right',fontproperties=font(12,True),color='#31373e')
    fig.text(.055,.829,'VIPL-HR   /   Fold 1   /   471 条录像    ·    MAE（次/分），越低越好',fontproperties=font(11),color='#444b53')
    x=np.arange(1,n+1)
    lo=1000; hi=0
    for i,(key,name,color) in enumerate([('mae','波形 FFT','#174874'),('head_mae','心率预测头','#b64a20')]):
        y=np.array([float(r[key]) for r in rows])
        lo=min(lo,y.min());hi=max(hi,y.max())
        ax.plot(x,y,linewidth=2,linestyle='-' if not i else (0,(5,2)),marker='o' if i==0 else 's',
                markersize=4 if n<=40 else 2.6,color=color,label=name)
        pos=int(y.argmin())
        ax.scatter([pos+1],[y[pos]],s=57,c=color,edgecolors='white',linewidths=1,zorder=5)
        note=f"{name}     最新 {y[-1]:.3f}     最低 {y[pos]:.3f}（第 {pos+1} 轮）"
        fig.text(.055+.464*i,.055,note,fontproperties=font(10.5,True),color=color)
    ax.set_ylim(max(0,math.floor(lo-.4)),math.ceil(hi+.8))
    ax.set_xlim(.65,max(n,2)+.35)
    spacing=1 if n<=15 else 5 if n<=55 else 10
    ticks=sorted(set([1]+list(range(spacing,n+1,spacing))))
    ax.set_xticks(ticks)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_xlabel('训练轮次',fontproperties=font(10),labelpad=5)
    ax.tick_params(labelsize=10,length=0,pad=7,colors='#344557')
    ax.spines[['top','left','right']].set_visible(False)
    ax.spines['bottom'].set_color('#bfc6cc')
    ax.grid(axis='y',color='#dfe4e8',linewidth=.8)
    ax.legend(loc='lower right',bbox_to_anchor=(1,1.015),ncol=2,prop=font(10),frameon=False,borderaxespad=0)
    for ext in ('png','svg'):
        p=Path(stem+'.'+ext)
        tmp=Path(stem+'.'+ext+'.tmp')
        fig.savefig(tmp,format=ext,dpi=150)
        tmp.replace(p)
    plt.close(fig)

if __name__=='__main__':
    if len(sys.argv)>1:
        draw(read(Path(sys.argv[1])/'trend.csv'),'mae_reference_30',30)
        sys.exit()
    n=0
    while True:
        if Path('trend.csv').is_file():
            rows=read(Path('trend.csv'))
            if len(rows)>n:
                for row in rows[n:]:audit(Path('.'),row)
                draw(rows,'mae_curve',100)
                n=len(rows)
                Path('curve.ready.tmp').write_text(str(n))
                Path('curve.ready.tmp').replace('curve.ready')
                print(time.ctime(),'updated',n,flush=True)
                if n==100:break
        if not Path('/proc/'+Path('run.pid').read_text().strip()).exists():
            if Path('trend.csv').exists() and len(read(Path('trend.csv')))>n:continue
            sys.exit('training process ended before epoch 100')
        time.sleep(8)
    import subprocess
    with Path('logs/final_verification.log').open('a') as out:
        subprocess.run([sys.executable,'-u','-B','verify_results.py'],check=True,stdout=out,stderr=subprocess.STDOUT)
    print('Verified 100 epochs.',flush=True)
