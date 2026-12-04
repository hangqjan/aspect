# 第五批正式化：typed weighted-representative viscosity covectors — 2026-12-04

## 改动与职责

本批将 frozen prototype 已有的 representative viscosity 修正从 `eta_basis` 专用标量
拆为完整 cell-coordinate covectors，放入现有 `ConservativeCBFControls`，不改 forward
离散、solver representative 选择或生产默认。

- `include/aspect/adjoint/operators/conservative_cbf_controls.h`：新增
  `WeightedRepresentativeViscosityDuals` 和显式
  `weighted_representative_viscosity_vjp(delta,W,alpha)`。
- 对应 `.cc`：按当前 velocity quadrature/material sampling 计算每个 locally owned
  active cell 的 additive/log-viscosity dual；正式模块不含任何 benchmark control basis。
- 原 `evaluate()` 保持不变，不隐式添加修正。Caller 在同一 P0 coordinate space 中将
  representative dual 加到已有 physical material dual，再进行方向收缩或优化。
- `instantaneous_prototype/prototype.cc`：移除专用修正积分，调用正式 API。导出全部 96 个
  P0 坐标的 corrected dual 与 representative contribution。合成材料、可选 P0 direction
  文件、测试 loss 与优化 driver 仍是 benchmark fixtures，不是正式 material/optimizer 接口。

## 原公式的坐标化

对实际 pressure-mass mean 使用的 `W=1^T M_p 1`、bordered transpose multiplier `alpha`、
assembled pressure scaling `S` 和 physical pressure difference
`delta_p = p_before_normalization - p_initial_denormalized`，原型已有修正为：

```
g_rep,eta[e] = integral_cell(e) alpha*S*delta_p/(W*eta^2) dV
g_rep,log[e] = integral_cell(e) alpha*S*delta_p/(W*eta)   dV
```

这两个 cell-coordinate dual 已包含 JxW，不是 Riesz values，不再乘 cell volume。
Log control 在积分点乘以 eta 后积分；由于 baseline eta 在 cell 内也可变化，不能用
cell-center eta 乘 additive dual 代替。返回向量按 active-cell index 编号，与已有 P0
material covectors 使用相同坐标。

该 API 迁移的是**既有 partial correction**，不宣称它是一般 normalized-mean quotient
或 Krylov representative 的完整导数。`W`、`alpha` 与 delta 必须来自同一个已接受 forward /
transpose snapshot；caller 继续记录 `F^T delta/S` representative defect 和 solver sensitivity。
原型的 accepted gradient precision 仍由端到端 FD/Taylor 证明，不用这一接口掩盖非零 defect。

## 支持合同

Serial native 3D Q2/Q1 shell、conservative continuity、standard non-BFBT pressure mass、
unaveraged coefficients、frozen material-state dependencies、fixed pressure scaling / mesh /
mapping / reference profile。拒绝非有限 delta/alpha、非正或非有限 W、错误/ghosted layout、
非正或非有限 eta。其他边界/非线性/时间依赖未因本批开放。

BFBT 使用不同的 pressure weighting，不能套用上述 `1/eta` 修正，因此显式拒绝。
原 P0 viscosity 和 Q1 density sampling 行为不变；本批不改变 P0/DG density denominator 的
unsupported 状态，也不无必要地限制已有 Cartesian P0 viscosity 通路。

## 独立验证的含义

固定状态检查使用**真实 forward preconditioner** 的 `M_p(eta)`，而不是重新实现一份同样的
积分当作参考。保持测试 delta 与 baseline `W0` 固定，对以下标量作材料 FD：

```
Phi(eta) = -alpha * (M_p(eta)*1)^T delta / (S*W0)
```

其 additive/log material derivatives 正好对应上面两个 covectors。这只验证已有 partial
correction 的采样、尺度和符号；不把固定 W0 的测试冒充 normalized quotient 的完整导数。
同时检查 zero multiplier 和三类非法输入拒绝。

Reduced tests 使用真实 native forward postprocessors、完整 normalization transpose、正式
serial backend 和所有 material/CBF/geoid VJP，覆盖：

- surface geoid、CMB geoid、full geoid；
- 两个 dense P0 directions 与两个单元坐标 directions（cell 0/48），覆盖 96 坐标表示；
- additive viscosity 与 log-viscosity；
- dense directions 要求完整 Taylor（原 threshold `order>1.8`）；unit-cell directions 做
  independent central/Richardson FD，明确不将弱局部曲率的 order 当成 Taylor 验收；
- 每个 baseline CSV 的 cell-dual contraction 与输出方向导数按浮点累加界核对。

这些是四个方向的数值验收，不是声称穷举了全部 96 个 unit directions，更不是任意高维
material model 或 production optimizer 已验收。

## 舍入对照与冻结材料

原版在每个 quadrature contribution 中先乘 benchmark basis，再全局累加。新版先形成
cell-coordinate dual，与原 material dual 在 cell 内相加，再作方向收缩。因此 eta/mixed
方向导数和由其计算的 Taylor remainder/order 可能出现少量浮点变化。

记录器保留实际差值，不要求这部分逐位相同；gradient comparison 使用明确的浮点界
`128*epsilon*max(abs(g_old),abs(g_new),1e-30)`。Taylor order comparison 的界由实际 gradient
差值、`h*g` 的乘法舍入和旧 remainder 推导，记录在每组比较中。**原 reduced FD/Taylor
阈值没有修改**。Forward FD、solver/state residual、compatibility、gauge multiplier 与密度
反演仍要求原始精确比较；敏感性中的梯度差分单独计入累加舍入界。

冻结 tag、学习包和历史报告不修改；本批新报告与源码不回写 frozen teaching snapshots。
首轮三个测试 driver 为增加 non-BFBT/Q2Q1 admission 主动终止；其 partial outputs 与
source hashes 保留，最终在收紧后的主程序上完整重跑，不将首轮终止视作数学失败。

## 复现

| 实际验收 | 结果 |
|---|---|
| 原六类 fixed-state VJP / FD / mutation gaps | 全部通过，与冻结结果逐位相同 |
| 原 18 组 reduced Taylor | 原 FD/Taylor 标准全部通过 |
| 冻结方向 gradient comparison | 最大绝对差 `2.0329e-20`，在逐组浮点界内 |
| 冻结 Taylor order comparison | 最大差 `1.3012e-13`，在 remainder 推导的舍入界内 |
| Forward FD、raw/augmented residual、compatibility、gauge multiplier | 与冻结/上一批精确比较通过 |
| 新 pressure-mass fixed-state FD | 24/24 通过，最大 absolute error `1.3834e-10` |
| 新多坐标 reduced checks | 24/24 通过，最大 directional error `7.5820e-11` |
| 其中 dense-direction Taylor | 12/12 通过，最低 order `1.97737` |
| 密度 synthetic inversion | 9 次接受迭代，11 次 evaluations，所有参数/loss/gradient 与冻结版逐位相同 |
| 原相关 unit regressions | 16 cases / 1009 assertions 通过，测试未修改 |
| 冻结学习包 | 294 source snapshots、44 framework files 与 tag 校验通过 |

最终三个 drivers 共执行 357 次真实 ASPECT 运行：原型 153 次、新 fixed-mass 60 次、
新 reduced 144 次。各树峰值分别约 253.5 / 152.3 / 211.2 MiB，耗时约 305.3 / 99.3 /
282.6 秒；drivers 并行执行，时间不可相加作为 wall clock。RSS sum 会重复共享页，
本批不声称此前客户端 80G 内存问题的根因已经修复。仅执行 Release，未重新验收 Debug
或 distributed shell；此前 Cartesian 行为未修改。

主程序与 prototype plugin 均为匹配的 Release build，主程序以 4 个编译进程重建。
完整旧验收仍用原 `instantaneous_prototype/run.py --suite all`，设置
`PROTOTYPE_REPRESENTATIVE='weighted mass'`。新增 driver：

```sh
python3 benchmarks/adjoint_compressible_stokes/production_integration/representative/run_checks.py \
  --aspect "$PWD/build-adjoint-release/aspect" \
  --plugin /tmp/aspect-integration-p5/prototype-release/libinstantaneous_compressible_prototype.release.so \
  --output /tmp/representative-fixed-new --suite fixed
python3 benchmarks/adjoint_compressible_stokes/production_integration/representative/run_checks.py \
  --aspect "$PWD/build-adjoint-release/aspect" \
  --plugin /tmp/aspect-integration-p5/prototype-release/libinstantaneous_compressible_prototype.release.so \
  --output /tmp/representative-reduced-new --suite reduced
```

测试通过后，`record_validation.py --runtime /tmp/aspect-integration-p5 --output /tmp/evidence-new`
执行冻结比较，并保留 summaries、实际 commands/PRM/environment、cell-dual CSV、成功及
首轮中止日志、memory traces 与逐文件 archive SHA256。

## 仍待接线

Native pressure-normalization、CBF、geoid composition、bounded serial backend 与当前 partial
representative control covectors 已位于正式模块。初始/accepted state capture、weighted mean
context lifetime、`Objective::Manager` / `InstantaneousStokesWorkflow` 接线、参数接口及 optimizer
仍需按既有架构完成。本批不开展 generalized representative pullback 或 forward 数学修复。
