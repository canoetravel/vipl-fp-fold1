"""只读查看本折训练、断点和最终评估进度。"""
from pathlib import Path
from datetime import datetime,timedelta
import json,re,time,statistics,os
base=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def alive(pid,needle):
    if not pid:return False
    try:
        p=Path('/proc')/str(pid)
        return p.stat().st_uid==os.getuid() and needle in (p/'cmdline').read_text() and (p/'stat').read_text().split()[2] not in ('T','Z','X')
    except OSError:return False
def report():
    now=datetime.now()
    s=read(base/'status.json')
    phase=s['stage']
    status={'awaiting_train_files':'等待训练数据','verify_train':'训练数据校验','checking_protocol':'检查配置','cpu_protocol':'核对代码与采样',
            'waiting_idle_GPUs':'等待空闲显卡','checking_idle_GPUs':'核对显卡状态','probe_wave':'波形训练前双卡预检',
            'wave':'波形预训练','probe_adapt':'心率适配前双卡预检','adapt':'心率适配','verify_test':'测试数据校验',
            'fixed_epoch_test':'固定第 200 轮测试','complete':'已完成','failed':'失败，请检查日志'}
    print(now.strftime('%Y-%m-%d %H:%M:%S'),'  VIPL-HR Fold 1  /  训练 86 人 37,816 窗口  /  测试 21 人 9,781 窗口')
    print('当前阶段',status.get(phase,phase))
    if phase not in ('complete','failed'):
        print('调度进程',s['pid'],'运行中' if alive(s['pid'],'supervise.py') else '未发现运行中的进程，以上可能是旧状态')
        if s.get('worker'):
            running=alive(s['worker'],next((x for x in s.get('command',[]) if x.endswith('.py')),'python'))
            print('工作进程',s['worker'],'运行中' if running else '已结束或正在切换')
    if s.get('gpus'):print('物理显卡',s['gpus'])
    if s.get('error'):print('错误',s['error'])
    if 'ready' in s:print('已匹配记录',s['ready'],'/',s['total'])
    for step,goal,label in [('wave',10,'波形预训练'),('adapt',200,'心率适配')]:
        d=base/'runs'/step
        if not d.exists():continue
        files=sorted(d.glob('epoch_???.json'))
        ck=sorted(d.glob('epoch-???/commit.json'))
        print(label,'已完成',len(files),'/',goal,'最近完整断点',ck[-1].parent.name if ck else '暂无')
        if files:
            last=read(files[-1])
            print('  最近一轮平均损失',round(last['losses'][0],5),'耗时',round(last['seconds'],1),'秒')
            if phase==step:
                seconds=statistics.median(read(p)['seconds'] for p in files[-5:])
                print('  按最近轮速预计本阶段剩余约',timedelta(seconds=int(seconds*(goal-len(files)))))
    if s.get('log'):
        f=Path(s['log'])
        print('当前日志',f)
        if f.is_file():
            with f.open('rb') as stream:
                stream.seek(max(0,f.stat().st_size-12000))
                text=stream.read().decode(errors='replace')
            hits=re.findall(r'VIPL_F1_FP_STEP (wave|adapt) (\d+) (\d+) ([^ ]+) ([0-9.]+)',text)
            if hits:
                _,epoch,batch,loss,seconds=hits[-1]
                print('最近记录为第',epoch,'轮，第',batch,'/ 1182 步，当前批次损失',round(float(loss),5))
            else:print(text.strip().split('\n')[-1][:270])
            print('日志最近更新距今',round(time.time()-f.stat().st_mtime),'秒')
    if phase=='complete':
        print('最终测试',json.dumps(s['metrics'],ensure_ascii=False))
        print('导出目录',s['weights'])
if __name__=='__main__':report()
