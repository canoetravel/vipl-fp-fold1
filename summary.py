"""Summarize and independently audit a completed 15-epoch VIPL experiment."""
import csv, json, time
from pathlib import Path
import numpy as np
from verify_results import check

def report():
    check()
    rows=list(csv.DictReader(Path('trend.csv').open()))
    assert len(rows)==15
    e,loss,mae,rmse,r=np.array([[float(row[k]) for k in ['epoch','train_loss','mae','rmse','r']] for row in rows]).T
    j=mae.argmin()
    s=['# FactorizePhys · VIPL-HR Fold 1','',
       '用已预处理的 HDF5，随机初始化，Fold 2–5 训练，Fold 1 每轮测试。每轮 10,315 个训练窗口、2,595 个测试窗口。160 帧一窗，步长 160。同一录像按时间顺序拼接后对 471 段录像分别计算 FFT 心率，录像等权。MAE 和 RMSE 单位为次/分。','',
       f'第 15 轮 MAE {mae[-1]:.3f}，RMSE {rmse[-1]:.3f}，r {r[-1]:.4f}。',
       f'测试集上观察到的最低 MAE 在第 {j+1} 轮，MAE {mae[j]:.3f}，RMSE {rmse[j]:.3f}，r {r[j]:.4f}。逐轮查看了测试集，最低值仅用于探索。','',
       f'第 1–5、6–10、11–15 轮的平均 MAE 依次为 {mae[:5].mean():.3f}、{mae[5:10].mean():.3f}、{mae[10:].mean():.3f}。最后五轮 MAE 范围为 {mae[10:].min():.3f} 至 {mae[10:].max():.3f}。','',
       '| 轮次 | 训练损失 | MAE | RMSE | r |','|---:|---:|---:|---:|---:|']
    for i in range(15):
        s.append(f'| {i+1} | {loss[i]:.5f} | {mae[i]:.3f} | {rmse[i]:.3f} | {r[i]:.4f} |')
    s.extend(['','已核对 15 份权重中的轮次与更新步数，并独立复算所有已保存窗口对应的 471 段录像心率及三项指标。'])
    Path('summary.tmp').write_text('\n'.join(s)+'\n')
    Path('summary.tmp').replace('summary.md')
if __name__=='__main__': report()
