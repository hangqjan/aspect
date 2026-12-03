# Instantaneous compressible adjoint 原型验收 — 2026-12-03

首版在以下明确范围内验收通过，已经完成真实 forward → native normalization → native CBF → full geoid → adjoint → 优化的闭环。实现为显式加载的 benchmark 插件与 Python 驱动，可实际运行反演；没有修改生产默认行为或既有 Cartesian workflow 的入口限制。

## 支持范围

原生 3D spherical shell，半径 0.5/1，默认 96 cells、两层径向单元、固定网格和串行 MPI 分区；Q2 速度/温度、连续压力，两侧齐次 no-slip。独立指定 reference density = exp(0.8 depth)，使用已验收 conservative weak mass baseline。物理材料密度为连续背景 + CG1 控制，黏度为 P0 additive/log 控制；材料对状态的依赖冻结。初始物理压力固定为零，native surface normalization 目标为 1.7；基准 pressure scaling = 2.3。

完整 CBF 路径包括实际 shared-node write-map transpose、压力均值去除、boundary mass inverse transpose、u/p state VJP、两条 compressible strain correction、direct viscosity/body-density、边界密度分母及 normalization transpose。Full geoid 组合 native volume-density、surface 和 CMB，并包含 geoid 自身边界平均密度的独立导数。

## 独立固定状态检查与 mutation

Debug/Release 各 6 类目标，分别对 velocity、pressure、constant pressure、additive eta、log eta、Q1 rho 做真实 native postprocessor 中心差分。人为加入非零散度速度，采用空间变化密度、非零观测和安全密度差。不是对同一个手写 replay 自检。

| 目标 | 六条路径最大绝对误差 | 遗漏 strain-state 的误差 | 遗漏 strain-eta 的误差 | 遗漏 denominator 的误差 |
|---|---:|---:|---:|---:|
| surface topography | 6.586e-11 | 1.673e+00 | 2.324e-02 | 5.508e-02 |
| CMB topography | 2.425e-10 | 4.509e-01 | 1.060e-01 | 5.960e-02 |
| mixed topography | 2.565e-10 | 1.712e+00 | 1.435e-01 | 1.101e-01 |
| surface geoid | 7.725e-11 | 5.427e+00 | 2.932e-01 | 1.092e-01 |
| CMB geoid | 1.215e-11 | 2.432e-02 | 5.493e-03 | 2.755e-03 |
| full geoid | 1.568e-10 | 5.920e+00 | 4.342e-01 | 1.496e-01 |

所有 omission mutations 均被检出。Normalization transpose 的常数配对小于 1e-9；原生 CBF 常数压力响应保留，并未要求其自身 gauge invariant。实际写入的 topography cache 与选中 writer 重放吻合。

## Reduced-objective Taylor

每个扰动都重新求解真实 Stokes，再运行原生后处理。Release 共 18 组、每组三个 Taylor 步长；另用两级中心差分 Richardson 外推判定导数精度。验收阈值预先固定为 abs error < 1e-9 + 1e-5 abs(gradient)，Taylor 阶数 > 1.8。原始中心差分、外推值和余项全部落盘。

| 目标 | eta / rho / mixed 均通过 | Taylor 阶数范围 | 最大方向导数误差 |
|---|---|---:|---:|
| surface topography | 是 | 1.880–2.004 | 2.125e-11 |
| CMB topography | 是 | 1.990–2.010 | 7.018e-12 |
| mixed topography | 是 | 2.003–2.148 | 6.474e-12 |
| surface geoid | 是 | 1.992–2.021 | 1.143e-11 |
| CMB geoid | 是 | 1.966–2.000 | 1.407e-12 |
| full geoid | 是 | 1.993–2.019 | 1.077e-11 |

Debug full-geoid 三组另行通过，最大误差 1.077e-11。最终 trace 诊断修改后 Release full-geoid 三组重复通过。Debug 在非零控制 (0.12,-0.08) 上另验两个密度方向，误差分别 3.427e-11、7.387e-12。

## 实际失败触发的最小代表解修正

没有先展开一般化 solver pullback。原 mean-border 版本的 surface-topography eta 中心差分误差在 h=0.01/0.005/0.0025 时为 1.718e-8/1.635e-8/1.615e-8；固定状态路径已通过，因此出现了具体缺失路径的数值证据。

只针对当前 mass-preconditioned solve，取 H = Mp 1 / (1ᵀ Mp 1)，对标量代表约束 Hᵀ(x_pre − x_initial)=0 做 transpose 和黏度导数。实际 Mp 使用 1/eta 权重。基准 eta 约束导数贡献为 1.59666e-8，补齐后误差随中心差分步长二阶下降，外推误差 2.39e-12。没有反传完整 Krylov 迭代，没有新增 pressure coupling assembler，也没有改变 forward representative。

## 最小残差和 compatibility 诊断

基准估计 primal residual = 1.71315e-13，请求 tolerance = 3.04574e-13；独立真实 residual：normalization 前 1.71311e-13，后 1.08103e-4。这个 forward 缺陷完整保留，未修改 residual 或投影 RHS。过去理论 residual-floor、舍入误差和 normalized/conservative 对照仍保留在原验收包。

伴随求解的是显式代表约束对应的 bordered transpose。原始 Kᵀλ−q 一般非零；其差为 −mu H，不能将 augmented residual 称作 raw residual。下面同时列出实际值。Compatibility pairing 使用 border 定标的实际右模式，不能直接比较成单位二范数定标。

| 目标 | 真实 augmented transpose residual | 真实 raw transpose residual | 实际 right-mode RHS pairing |
|---|---:|---:|---:|
| surface topography | 2.131e-15 | 3.220e-07 | 3.603e-06 |
| CMB topography | 5.953e-16 | 2.058e-07 | -2.302e-06 |
| mixed topography | 1.910e-15 | 2.150e-08 | -2.406e-07 |
| surface geoid | 1.406e-15 | 4.651e-09 | -5.204e-08 |
| CMB geoid | 1.190e-16 | 1.088e-09 | -1.217e-08 |
| full geoid | 1.385e-15 | 5.494e-09 | -6.148e-08 |

基准实际 pressure-mass representative defect = 1.435e-09；有限 inner-solve 误差的影响由真实 reduced tests 检验，没有宣称该标量代表模型对任意求解器严格成立。

## 初始压力、tolerance 和 scaling 敏感性

| 目标 | 改动 | ΔJ | 最大 abs(Δdirectional gradient) |
|---|---|---:|---:|
| mixed topography | {'initial_pressure': 0.1} | -1.045e-08 | 3.801e-08 |
| mixed topography | {'initial_pressure': -0.1} | 1.047e-08 | 3.801e-08 |
| mixed topography | {'tolerance': '1e-10'} | -8.070e-13 | 3.174e-12 |
| mixed topography | {'pressure_scale': 0.7} | -1.538e-13 | 4.934e-13 |
| mixed topography | {'pressure_scale': 7.1} | -1.620e-13 | 1.081e-13 |
| full geoid | {'initial_pressure': 0.1} | -2.673e-09 | 4.273e-08 |
| full geoid | {'initial_pressure': -0.1} | 2.673e-09 | 4.273e-08 |
| full geoid | {'tolerance': '1e-10'} | 2.952e-12 | 4.740e-12 |
| full geoid | {'pressure_scale': 0.7} | 2.591e-13 | 7.885e-13 |
| full geoid | {'pressure_scale': 7.1} | 1.541e-13 | 2.278e-13 |

初始压力 ±0.1 改变 mixed-topography 的 eta 梯度约 9.69e-9，高于该方向约 1.22e-9 的精度标准。因此不接受任意初始压力不变性的主张；首版明确固定零初始物理压力。不同代表解导致的不同结果是已量化限制，不是被隐藏的梯度通过。固定该约定后，方向导数测试和实际优化都通过。Tolerance/scaling 对照的梯度差均在约 1e-12 量级。

## Synthetic inversion

使用 full native geoid 的 degree 2–4 系数作为合成观测，包含体积和两侧动态地形；固定同一网格/分区，以两个 CG1 密度基函数振幅作为优化变量。观测来自独立 truth forward，目标按 G 归一化，无自重力。优化器 L-BFGS-B，振幅 bounds [-0.3,0.3]。

从 (0,0) 出发，9 次优化迭代、11 次 forward/adjoint objective evaluations：

- 真值：(0.12, -0.08)；恢复：(0.12000000000952, -0.07999999997246)。
- 目标：4.558129e-04 → 1.339009e-23；下降 3.404e+19 倍。

![真实优化过程](figures/synthetic_inversion.png)

这是两参数、同网格的 synthetic inverse benchmark，不能据此声称高维反演或跨网格物理辨识能力已经验收。

## 问题分类与保留限制

| 分类 | 当前结论 | 处理 |
|---|---|---|
| forward accuracy issue | 曲面求积、normalization 放大 residual、native CBF gauge dependence | 保留实测数据，独立数值方法研究；未改 forward |
| forward well-posedness issue | singular Stokes 需明确 representative | 固定初始压力与上述受限 mass representative；未要求理论完美 |
| forward determinism issue | native writer 在固定分区可重放，跨分区可变 | 首版仅串行固定分区，不宣称 MPI partition independence |
| adjoint implementation issue | 完整 CBF/geoid、normalization、受限代表约束的黏度路径 | 固定状态、mutation、真实 reduced Taylor 和 inversion 通过 |

第一轮 synthetic truth 的连续密度 trace range 为 1.74527e-13，触发复制自 affine Cartesian 的 128-epsilon 数值检查。已限定 exact analytic+CG1 材料类型，并在 shell 原型中将逆映射舍入检查设为 4096 epsilon，相应实际 trace range 单独输出。未修改取值或 pullback，未允许 P0/DG density，也未改变 Cartesian guard。原失败保留。

未包含：分布式可扩展 transpose、free-slip/hanging constraints、任意初始压力不变性、非线性/时间依赖、explicit compressibility 等效隐式化、曲面 CBF 重设计、自重力。生产默认及 Cartesian M3a/M3b 物理源码不变。

## 回归、内存与复现

既有 124 个 C++ 文件与前次 native-graph/Cartesian 基线哈希一致。相关原测试 Debug/Release 各 16 cases / 1009 assertions 通过，未修改 regression tests。受内存监控的 ASPECT 测试进程树峰值低于 255 MiB，客户端 RSS sum 峰值约 1884 MiB；RSS sum 会重复计算共享页。没有复现历史客户端 80G，不能据此宣称其根因已修复。

复现入口：[README](README.md)、[run.py](run.py)、[decision log](DECISIONS.md)。全部 PRM、环境、真实后处理输出、失败记录、梯度与反演历史、内存轨迹和源文件快照保存在 [验收归档](validation_2026-12-03/metadata.json)。旧 mean-border、旧 trace guard、首次 Debug executable 路径错误均保留为历史失败；后续成功分阶段验收有独立目录，不覆盖成“原 run 全部成功”。
