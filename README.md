# FactorizePhys + VITAL 心率辅助头 · VIPL-HR Fold 1

在原版波形损失上叠加 VITAL 的心率辅助监督。仅包含 FP 训练阶段。训练标签来自训练折各个窗口参考波形的 FFT。心率头将 160 点波形映射至 256 维，经 GELU 和 Dropout 0.1 后输出一个心率值。总损失为 L_wave + 0.01 × (MSE + SmoothL1)，其中 SmoothL1 的 beta 为 10。

## 实验设置

| 项目 | 配置 |
| --- | --- |
| 协议 | 官方 Fold 2–5 训练，Fold 1 每轮直接测试 |
| 训练 | 86 人，1,904 条录像，10,315 个片段 |
| 测试 | 21 人，471 条录像，2,595 个片段 |
| 输入 | 30 Hz，完整 160 帧窗口，步长 160，RGB 从 64×64 双线性插值到 72×72 |
| 模型 | Standard FactorizePhys，FSAM 残差，NMF 迭代 3 次 |
| 优化 | 随机初始化，种子 100，Adam，OneCycleLR，峰值 0.001，batch 4，100 轮 |

参考波形按整条录像标准化后切窗。训练器保留原版批次标准化和 dim=0 负皮尔逊计算。主指标是按录像时间顺序拼接波形后计算的 FFT 心率 MAE，每条录像等权。逐轮查看同一个测试折，因此最低 MAE 只用于观察趋势。两分支总轮数不同，OneCycleLR 的学习率轨迹也不同。

## 运行

使用 Linux、Python 3.10、NVIDIA GPU 和匹配的 PyTorch 环境。原实验使用 CUDA 11.8 版 PyTorch。每个分支使用独立干净的工作目录。在仓库根目录执行，FP_GPU 填已获准使用的空闲物理卡号。

```bash
python -m pip install -r requirements.txt
export VIPL_ROOT=/path/to/VIPL
export FP_GPU=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python bootstrap.py
python launch.py --probe
python launch.py
```

数据需自行获得授权并准备好缓存。目录下需有 VIPL_fold/fold1.mat 至 fold5.mat，以及 p*/v*/source[123]/ 下的 video.avi、rate.txt 和 sample.hdf5。HDF5 应包含 float32 的 video_data（3,T,64,64，RGB 原值）与 ecg_data（T，已重采样的参考脉搏波形）。原实验缓存缺少 3 条训练录像。脚本严格检查缓存数量及各折统计，其他缓存版本可能无法通过。

`bootstrap.py` 按固定修订获取上游文件，校验 SHA-256，运行 adapt.py 生成训练器，然后构建本地清单。只检查上游代码可执行 `python bootstrap.py --sources-only`。离线时可将 FP_SOURCE 和 VITAL_SOURCE 分别指向对应上游仓库根目录。来源与引用见 [NOTICE.md](NOTICE.md)。

`build_hr.py` 只处理训练折。启动前用合成波形校验加速 FFT 和上游评分一致。若已有同口径的 30 轮输出，可选执行 `python fft_hr.py <旧输出目录>` 回放核对。预处理仅在新工作目录执行一次，防止覆盖已生成的训练标签。

## 结果与复核

- `trend.csv` 记录每轮损失、录像数、MAE、RMSE 和 Pearson r。
- `checkpoints/` 保存每轮权重、优化器、调度器和随机状态。中断后保留原目录和环境变量，再次运行 `python launch.py` 续训。
- `evaluation_out/` 保存每条录像的心率和窗口波形。运行 `python verify_results.py` 从缓存和保存的波形独立复算。
- `settings.json` 和 `status.json` 分别记录实际配置和运行状态。

心率头单独按录像内所有窗口预测值的均值计分。查看 trend.csv 中的 head_mae、head_rmse、head_r。losses/ 保存逐批损失与抽样梯度。训练启动并生成 run.pid 后，可另开终端运行 `python curve.py` 同步画图。中文字体建议安装 Noto Sans CJK。
