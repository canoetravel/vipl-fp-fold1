# VIPL-HR Fold 1 · 旧 HDF5 缓存的 FactorizePhys

这个分支保存以旧版 VIPL-HR HDF5 缓存训练的独立实验。原版重建缓存见 [main](../main)。

## 数据和标签

旧缓存已在 30 Hz 时间轴上保存 64×64 的 `video_data` 和同索引的接触波形 `ecg_data`。加载后将 160 帧片段插值到 72×72。同起点的 159 点接触波形既是波形预测标签，也用于 FFT 取主频、生成标量 HR 标签。录像级参考使用设备 `gt_HR.csv` 中有效心率的整段均值。

训练从只用 PURE、UBFC 和 BUAA 训练的固定 PUB FP 权重初始化。在官方 Fold 2–5 内固定 74 人训练、12 人验证。模型用 FactorizePhys + FSAM 和心率回归头，每轮保存编码器、头、优化器、调度器和随机数状态。

## 文件

| 路径 | 用途 |
|---|---|
| `timing_probe.py`、`prepare.py` | 核查旧缓存时间轴，并生成窗口及标签清单 |
| `train.py`、`fp_backend.py` | 定义联合训练和评分，加载外部已校验的 FactorizePhys |
| `long200.py` | 每轮保存并验证的原始长训入口 |
| `batch200.py` | 先训练并保存、结束后统一验证的调度版本 |
| `parallel_train.py`、`parallel_validation.py` | 独立 GPU 训练与验证进程 |
| `early_finish.py` | 提前结束训练时，从已保存轮次选择检查点并测试 |
| `fold1_test_every5_20261217/sweep.py` | 对已保存的每 5 轮权重做统一回顾测试 |

## 在有访问权的环境中运行

需要 Python 3.10+、PyTorch CUDA、已获授权的 VIPL-HR 原始数据、官方划分，以及旧版 `sample.hdf5`。公开分支包含源码、配置示例和汇总指标。视频、HDF5、标签清单、逐样本结果和模型权重由获授权的使用者在本地准备。

设置以下路径：

    export VIPL_RAW_ROOT=/path/to/authorized/VIPL
    export VIPL_RECONSTRUCTION_ROOT=/path/to/reconstruction-receipts
    export RPPG_TOOLBOX_ROOT=/path/to/pinned/rPPG-Toolbox

在项目根目录提供经过核验的 `init/encoder.pt`、`init/hr_head.pt`、`init/provenance.json`，并使用本地 467 条测试录像清单生成设备参考值。设备参考路径是 `official_reference.json`。测试准备时按录像核对原始 `gt_HR.csv` 哈希。

    python timing_probe.py
    python prepare.py train
    python long200.py

以上是串行验证入口。对于两个独立 GPU 的运行方式，请查阅 `parallel_train.py` 和 `parallel_validation.py`。现有 GPU 闸门以实验中验证过的 RTX 3090 为目标，默认训练、验证卡号为 2、4。

## 录像级结果

长训在第 140 轮提前停止。第 85 轮由 12 人验证集的最低录像级 MAE 选出，并用该权重测试 Fold 1。额外对第 5–140 轮的每 5 轮断点回顾评测，同样由第 85 轮取得最低 MAE。

| 第 85 轮 | 录像数 | MAE | RMSE | Pearson r |
|---|---:|---:|---:|---:|
| 验证集 | 265 | 5.5069 BPM | 7.4798 BPM | 0.7959 |
| Fold 1 | 467 | 5.1038 BPM | 7.2453 BPM | 0.8340 |

[VIPL-HR 官方说明](https://vipl.ict.ac.cn/en/resources/databases/201811/t20181129_32716.html) · [VITAL 论文](https://arxiv.org/html/2610.19052v2) · [依赖与数据许可说明](NOTICE.md)
