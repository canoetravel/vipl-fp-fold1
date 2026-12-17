# 数据、依赖与引用

- VIPL-HR 由中国科学院计算技术研究所 VIPL 团队提供。需要从[官方数据页](https://vipl.ict.ac.cn/en/resources/databases/201811/t20181129_32716.html)申请，并遵循[数据使用协议](https://vipl.ict.ac.cn/resources/databases/201811/P020250418547807532053.pdf)。
- 引用 Niu, Shan, Han, and Chen, *RhythmNet: End-to-End Heart Rate Estimation From Face via Spatial-Temporal Representation*, IEEE TIP 2020。数据集论文为 Niu, Han, Shan, and Chen, *VIPL-HR: A Multi-modal Database for Pulse Estimation from Less-constrained Face Video*, ACCV 2018。
- 模型依赖 [rPPG-Toolbox](https://github.com/ubicomplab/rPPG-Toolbox) 的 FactorizePhys 实现，实验固定在修订 `b7500b848f84ad7f86e277b4612563b69f4f88f9`。请从上游取得源码并遵守上游的 Responsible AI Source Code License。
- [VITAL](https://arxiv.org/html/2610.19052v2) 的作者代码见 [XiaoYANG274/VITAL](https://github.com/XiaoYANG274/VITAL)，使用修订 `76de840a3c4dc2c64d085659d39c0ff825b45a77` 的接口或实现参考。
