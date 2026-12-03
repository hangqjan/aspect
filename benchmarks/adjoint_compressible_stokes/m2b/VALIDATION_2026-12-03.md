# M2b 验收 — 2026-12-03

前置 native forward/MMS 验收完成后，实现 conservative 专用的分布式增广转置逆。
Debug、Release 各 58 个真实 forward + transpose 算例，共 **116 个全部通过**。

| 指标 | Debug | Release |
|---|---:|---:|
| 最大外迭代数 | 30 | 30 |
| 与独立直接解的最大相对差 | 6.463e-10 | 6.463e-10 |
| 最大真实残差 / 实际要求容差 | 0.9844751 | 0.9844723 |
| 独立重算的最大绝对残差 | 2.9174e-9 | 2.9174e-9 |

绝对残差取决于种子范数；每个算例均按其实际容差逐一验收，不能将上述最大绝对值
与任意另一算例的容差混用。[逐例 Debug](validation/summary-debug.json)、
[逐例 Release](validation/summary-release.json)分别记录估计残差、实现内真实残差、
Python 独立真实残差、要求容差、规范乘子、迭代数和直接解误差。

覆盖 2D/3D、串行/MPI-2、原非对称浮力材料与制造解、网格细化、压力缩放
0.1/2.3/10、参考密度倍数、常数参考密度、surface/volume gauge；种子含 raw
pressure、velocity-only 及 gauge-invariant pressure。raw pressure 的非零规范
乘子被保留，并与直接解对照；没有投影目标种子来伪装兼容性。

每例另检查：零种子精确为零；无效容差、错误 mean 和单 rank NaN 均在所有 rank
拒绝并保持调用者输出；forward 状态、矩阵和 RHS 不变。MPI 额外修复了稀疏边界
积分的集体 Add 阶段、单元素规范变量的集体写入，以及 ghosted 状态的范数检查。

原有相关 regression filter 在两个 build 均为 **24 cases / 1287 assertions**；
保守专用单元测试串行为 **2 cases / 70 assertions**，MPI-2 每 rank
**2 cases / 40 assertions**。原测试源码保持不变。

完整实际矩阵、约束、RHS、状态、种子、mean、伴随解、输入和运行日志已归档；
[metadata](validation/metadata.json)包含源码与压缩矩阵 SHA-256。前一阶段的原始
normalized 不兼容、normalization 前后残差与大压力漂移数据继续保留于原目录，
本阶段没有重写或纠正这些问题。

限制见 [决策日志](DECISIONS.md)。本验收只开放 M3a 的下一阶段接入工作，不声称
任意密度对比、任意约束/几何或网格无关预条件性能已获证明。
