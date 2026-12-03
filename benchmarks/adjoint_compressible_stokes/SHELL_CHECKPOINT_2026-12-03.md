# 球壳扩展续接记录 — 2026-12-03

**后续用户指令已更新方向：** 先调查原生 forward 的 discrete-adjoint consistency，
不再要求先修复所有 forward accuracy 问题，也暂不新增曲面 CBF forward 离散。
当前结论与实现见 [原生图调查](ADJOINT_CONSISTENCY_2026-12-03.md)。
本文件其余内容保留为当时 checkpoint；其中的暂停和前置门槛不代表当前状态。

## 当前状态与任务边界

用户明确选择新增**显式可选**曲面 CBF observation discretization，并要求将
M2-shell、M3b-curved、M3c-volume、M3c-full 分开。现有 Cartesian M3a/M3b
科学代码与测试行为不变，生产默认未改，未开放球壳/边界 geoid 生产入口。
没有提交、推送、stash 或删除用户工作。

用户此前要求接近额度时暂停，随后报告界面仍有 23%，任务已继续推进。
最后额度工具返回 primary usedPercent=100、剩余 0%，与用户较早界面读数不一致；
此时完成当前核查、归档后暂停，不自动重置额度或购买。恢复时以用户新指令为准。

## M2-shell：数学分析

对 r=Kx-b，定义 p_after=p_before-c（均为求解器缩放坐标），应验证
`r_after = r_before - c K n_constant`。现有诊断记录的是相反号的
`scaled_pressure_shift=s=p_after-p_before=-c`，故
`normalization_residual_identity_error=||r_after-r_before-s K n_constant||`。
不要把两种符号定义混用。

Native MappingQCache(4) + Q2/Q1 的压力块使用三点 Gauss，粗球壳分部积分缺陷
约 0.09893；四/五/六点对照约 2.858e-4 / 2.738e-7 / 6.048e-13。
无滑移时六点积分消除常数压力右模缺陷。梯度形式与高阶积分仍为**测试插件**，
没有修改默认 forward，也未添加 RHS projection 或 residual correction。

曲面 free-slip 是另一问题。原生 `core.cc` 对非变形边界使用
`compute_no_normal_flux_constraints(..., use_manifold_for_normal=true)`。
粗网格约束后：支持点径向测试行范数约 2.23e-16；面内 Gauss 点约 0.1788；
积分边界通量泛函范数约 0.005913。它们是允许速度空间的泛函范数，不能解释为
当前解有 17.9% 泄漏。无滑移对照全为零。原生曲面 free-slip 并不保证
`∫boundary p v·n=0`，所以压力梯度形式省略的边界项不能直接忽略。

粗无滑移自由矩阵 1896 维，数值左右零空间各 1 维；SVD 兼容性 floor 估计
1.68e-18。常数压力偏离实际右零空间的距离 0.002737。
粗 free-slip 自由矩阵 2672 维，当前阈值下左右零空间也各 1 维；另有约
1.445e-6、1.454e-6、1.458e-6 的小奇异值，不能直接宣称存在三个精确旋转零模。
兼容性 floor 估计 4.90e-17。高阶压力积分后常数右模仍有约 0.001110 的归一化
缺陷，梯度形式常数右模约 4e-17；两者差异包含真实离散边界项，不只求积误差。
这里的 assembly-only 数据没有执行 primal solve，不可当作 forward 验收。

收尾独立核查确认 `(K_div-K_grad)n = -s_p E^T boundary_flux / sqrt(n_pressure)`：
free-slip 误差 5.03e-16、no-slip 误差 2.29e-16。高阶积分后保留的差异确为
边界项，而非尚未消除的体积求积误差。这两个收尾检查均为 assembly-only。

## M2-shell：源码与实验

- 共享实验插件暂在 `m3c/density_audit.cc`；原生、梯度、可变高阶压力三个分支
  都仅通过测试环境变量选择，未知实验 assembler 不进入生产 adjoint 能力清单。
- `m2_shell/constraint_audit.h` 检查支持点/面内、径向/实际映射法向、约束后的
  边界通量泛函及实际状态的法向速度/质量通量；后两项在 assembly-only 中仅为初始状态。
- `m2_shell/run_case.py` 支持 no-slip/free-slip、assembly-only/forward、refinement、
  MPI、pressure scaling、工程/严格容差及小矩阵导出。重复执行使用新的 attempt 目录，
  不覆盖原始实验。
- `m3c/analyze_matrix.py` 独立 SVD、实际左右模式、兼容性 floor 与矩阵残差重算；
  压力块独立积分已正确应用 free-slip 的完整约束 transpose。
- Release refined shell：两个实验方案在 1e-12 各通过 2/4；串行真实残差仍超容差。
  原始失败完整保留。另立 1e-10 工程对照：各 4/4 通过；原生仍 0/4。
  不得将工程对照称为 1e-12 理论标准通过。

后续首先系统化 mapping degree × quadrature order × refinement × MPI 对照。
当前实际正演 mapping 固定原生 4；其他 mapping degree 的实验尚未实现。
继续检查实际旋转模式、边界项与 weak mass flux；不把 nodal free-slip 当作强不可渗。
严格区分求解器估计、独立 true residual、数值零空间 floor 与舍入误差。

## M3b-curved：独立问题与已批准设计方向

即使采用通过工程残差门槛的高阶压力方案，原生 CBF 的 fixed-state 物理压力
平移 0.001 仍导致最大地形导数约 0.01547967149；surface/CMB 压力均值都正确
增加 0.001。Debug/Release、MPI1/2 重现。状态和两个后处理缓存随后恢复。
共享节点法向 trace 范围约 1.12e-6，候选 h 范围约 1.00e-8。
实际 MPI 写入 h 差约 2.28e-9，其中可能含 primal 求解噪声，尚未完整归因于 writer。
这些结果不得与 Stokes 压力零模缺陷混为一谈。

用户指定的首选候选是：仅在 CBF 对应边界的局部 recovery 输入中使用
`p - mean_boundary(p)`，surface/CMB 独立；不改全局 solution，之后不得再次减均值。
若均值功能 F 满足 F1=1，局部压力映射 P=I-1 F 对常数扰动为零，transpose 是
`P^T=I-F^T 1^T`。这说明候选的 gauge cancellation 路径，不证明 traction 精度。
必须把 raw residual、mass inversion、normal contraction、mean subtraction 每级
保存并与 native 对照，分别度量导数正确性和连续物理量逼近误差。

还要比较解析球面径向法向与一致边界质量矩阵恢复法向；定义明确的 scalar
boundary DoF owner、add 归约和唯一 trace，禁止任意 insert/overwrite。
新 forward observation + JVP/VJP 必须共同设计，覆盖均值 transpose、compressible
strain、直接黏度、volume/support 密度、denominator 和全部采样路径。
目前尚未实现新的曲面 CBF forward observation；原生默认不变。

验收：pressure shift 多幅度、surface/CMB/mixed、解析/制造 traction、Cartesian
regression、曲面网格收敛、MPI、state/material dot products、真实 forward FD、
完整 reduced Taylor、pressure scaling 和 solver tolerance。不得预设候选正确。

## M3c-volume：已实现原语与验证边界

新增 `DensityGeoidOperator`，位于 `include/aspect/adjoint/operators/` 和同名 source。
它按原生密度球谐积分的实际 quadrature 返回含 JxW 的物理密度 covector，逐单元
调用 consumer；与 Q1/P0 采样和 Riesz 分开，内存不累计全域历史。不包括 self-gravity、
材料状态依赖、边界 topography、可变 reference radius/gravity 的导数。

Debug/Release 构建完成。实际插件测试每种构建 4 个 MPI/gauge case，每 case 12 项
固定状态 FD，共 96 项：常数/边界/内部/随机 Q1 方向，degree 0、2、2–4，
不同固定参考半径和重力。最大 FD 误差 5.63e-11。
生产原语的 Q1 dual 与独立逐点积分差约 4e-18。
原生 P0 平均核不能复用作 Q1 导数：基准方向误差约 3.215e-4。
这些是 direct observation VJP 检查，不是完整 reduced geoid 验收。

下一步可独立完成体积目标的 coefficient residual seed、物理密度采样/pullback
接线与非零目标测试；在 M2-shell 未通过前不得开放完整球壳 reduced workflow。

## M3c-full 与原有基线

Surface/CMB topography geoid 在 M2-shell 和 M3b-curved **完整验收前保持关闭**。
Self-gravity、时间依赖、显式 compressibility 等效隐式化不在本阶段。
现有 Cartesian 科学源码/fixtures 的历史哈希保持一致。唯一对既有 M3b 工具的
更新是 `memory/guarded_run.py`：新运行开始先清掉旧 summary，避免把失败重跑误认
为上轮成功；物理算子和原有 regression 源码未动。这项工具改动需在新 provenance
中单独记录，不重写既有 M3b 验收包。

## 续接入口与保存

原始 runtime：`/tmp/aspect-conservative-m3c`、`/tmp/aspect-m2-shell`。
本轮只使用本地工具，日志落盘，测试受 2 GiB 进程树及客户端监控保护；小 SVD
峰值约 227 MiB，未稠密化 28,690-DoF 系统。编译已完成的 host/plugin 均有本地日志。
初始 `m3c/density_validation` 是历史 source epoch，保留不覆盖。
新增 `shell_checkpoint_2026-12-03` 包保存本轮结果、源码快照和哈希。

恢复时先读本文件、四阶段用户决策，再查看包内 metadata 和最后两个
constraint/export 收尾检查。不要把本轮 partial audit 标记为任一完整里程碑验收。
