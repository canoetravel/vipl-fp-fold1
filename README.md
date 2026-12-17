# VIPL-HR Fold 1 · 原版重建缓存的 FactorizePhys

这个分支保存原版 Fold 1 FP。使用 VIPL-HR 官方按人分折，Fold 2–5 的 86 人训练，Fold 1 的 21 人测试。数据检查后计分范围为同一批 467 条 RGB 录像。旧 HDF5 对照见 [legacy-hdf5-vipl](../legacy-hdf5-vipl)。

## 数据和标签

先裁脸并缩放到 72×72，再按采集时间戳（部分机位使用采集速率元数据）重采样到 30 Hz。每隔 36 帧切出 160 帧视频，并取同起点的 159 个接触脉搏波形采样点。标量 HR 是该窗内设备心率有效读数的均值。接触波形的 FFT 主频用于质量检查，和设备 HR 差值超过 12 BPM 的窗口会被剔除。

## 文件

| 路径 | 用途 |
|---|---|
| `fold1/prepare_fold.py` | 从本地固定缓存回执及官方划分生成窗口清单 |
| `fold1/vipl_inputs.py` | 校验清单和缓存，按窗口加载视频、波形和 HR |
| `fold1/train_fp.py` | 波形预训练、联合 HR 适配及断点导出 |
| `fold1/evaluate_fp.py` | 用固定第 200 轮权重生成 Fold 1 逐窗预测 |
| `fold1/supervise.py` | 预检、GPU 调度、训练和固定终点评测 |
| `fold1/check_protocol.py` | 校验参考训练器、折划分和采样配置 |
| `audit_20261216/recording_eval.py` | 聚合同一录像的预测，计算录像级指标 |

## 在有访问权的环境中运行

需要 Python 3.10+、CUDA、已获授权的 VIPL-HR 数据和官方 `VIPL_fold/`。按固定缓存回执准备 `records/VIPL/` 内的 `rgb.npy`、`pulse.npy`。这些输入、真人数据、逐条标签、逐条预测和模型权重保存在各自的受控实验环境中。公开仓库只包含程序和聚合结果。

设置三个路径后，先生成 `fold1/execution.json`，再构建清单和运行监督程序。

    export VIPL_RECONSTRUCTION_ROOT=/path/to/reconstructed-cache
    export VIPL_TOOLBOX_PARENT=/path/to/directory-containing-repro_assets_r1
    export VITAL_AUTHOR_ROOT=/path/to/author-vital-checkout
    export VIPL_CACHE_INVENTORY=/path/to/cache/RESTORE.json
    python fold1/register_execution.py
    python fold1/prepare_fold.py
    python fold1/supervise.py

缓存回执要求 `full_receipt.json` 与 SHA-256 校验记录，由 `VIPL_CACHE_INVENTORY` 指向 `RESTORE.json`。复算录像级指标还需要本地 `audit_20261216/official_reference.json`。如需比较历史参考训练器或导出完整移交包，可设置 `VIPL_FP_REFERENCE_ROOT` 指向本地的参考实现目录。原实验监督程序按双 A100 设置，移植时须按实际资源审查 GPU 筛选和批量配置。

## 固定结果

第 200 轮在 Fold 1 的录像级 MAE 为 **7.5381 BPM**，RMSE 为 **10.5399 BPM**，Pearson r 为 **0.5395**。同一套样本曾回顾评测第 20–200 轮、每隔 20 轮一个断点。第 80 轮的 MAE 为 **7.2350 BPM**，属于测试折回顾指标。

[VIPL-HR 官方说明](https://vipl.ict.ac.cn/en/resources/databases/201811/t20181129_32716.html) · [VITAL 论文](https://arxiv.org/html/2610.19052v2) · [依赖与数据许可说明](NOTICE.md)
