# M3a 验收 — 2026-12-03

在 native conservative forward/MMS 与分布式 M2b 验收后，完成受限的
instantaneous velocity objective 与独立物理 P0 控制梯度接入。
normalized 默认行为和旧 incompressible 分支保持不变。

## 最终结果

| 指标 | Debug | Release |
|---|---:|---:|
| 实际 forward + 生产 adjoint + 独立控制 API 算例 | 157 | 157 |
| reduced-gradient 检查组 | 39 | 39 |
| 可辨识的 Taylor 阶数范围（每套 31 个） | 1.98876–2.01025 | 1.98876–2.01025 |
| 最细步长 FD 最大绝对差 | 8.979e-12 | 8.979e-12 |
| 最细步长 FD 最大相对差 | 1.452e-5 | 1.452e-5 |
| 最大 forward 真实残差 / 实际要求容差 | 0.957314 | 0.957314 |
| 最大 transpose 真实残差 / 实际要求容差 | 0.935706 | 0.935736 |
| P0 对偶/Riesz 配对最大差 | 2.542e-21 | 2.118e-21 |
| 生产 additive kernel 与独立控制 API 最大差 | 9.977e-22 | 9.977e-22 |
| 明确拒绝测试 | 7 | 7 |

合计 **314 个实际算例、78 组导数检查、14 个拒绝测试全部通过**。
Taylor 阶数只统计高于舍入误差阈值的余项；linear objective 的 density 方向是
仿射关系，其接近零的高阶余项不伪造为可测二阶。单步长的扩展配置通过 central FD，
不声称该单点提供网格或步长收敛阶。

[Debug 逐例记录](validation/summary-debug.json)、
[Release 逐例记录](validation/summary-release.json)保留所有有符号扰动、目标值、
方向梯度、FD、余项与阶数。[元数据](validation/metadata.json)包含当前实现源文件哈希、
完整数据清单、跨 build 对照和旧测试源码不变的核验。

## 覆盖范围与公式约定

- squared velocity misfit 与独立 linear velocity functional，均有非零空间目标。
- 正种子 K^T psi=J_x，材料梯度 -psi^T R_m；旧 incompressible 约定不被重写。
- additive viscosity、log viscosity、buoyancy density 三种独立物理 P0 控制；
  log eta 链在积分点计算，L2 Riesz 通过单元体积质量矩阵显式定义。
- 2D 个别 boundary/interior 单元、mixed/random 方向和多步长 signed forward 重求解。
- 实际三维材料系数含横向变化，不是将二维结果沿第三方向复制。
- serial/MPI-2、pressure scale 0.1/2.3/10 与自然缩放、surface/volume gauge、
  variable/constant reference density。常数 reference 测试保留 compressible 材料标志，
  不将其应变定律错误等同于旧 incompressible 应变定律。
- 使用实际 forward assembler 类型的 coefficient VJP、实际 normalization 积分规则的
  pressure mean、实际后归一化残差；参考密度使用 conservative 自身的梯度形式。
  本阶段三种物理控制均固定独立 rho0；参考 profile 参数反演未开放。

三维基准方向梯度约为：additive eta=-3.10836e-7，log eta=-3.27802e-7，
rho=9.72850e-7。其 natural/surface serial 与 fixed-scale/volume MPI 结果一致。
这类非零结果避免由零敏感方向构成空泛的 FD 通过。

## 真实残差拦截与求解配置选择

第一轮 natural-scaling MPI 扰动实际被准入检查拒绝：cheap solver 返回估计
4.87273e-13，而最终真实残差约 5.45e-13，超过要求的 4.98524e-13。
将其 cheap tolerance 收紧十倍仍未通过真实残差。上述失败和完整日志均保留在
[原始准入实验](initial_tolerance_rejections/README.md)。

最终 fixture 显式选择 `Number of cheap Stokes solver steps = 0`，使用 ASPECT
已有的 expensive preconditioner，维持 `Linear solver tolerance = 1e-12`。
同一扰动真实残差降至约 5.45e-14，通过原有验收标准。没有改动默认 solver 参数，
没有改 K、RHS、残差定义或 1.05 比较余量，也没有增加 projection/residual correction。

另外，Surface pressure=1e8 的负测试保留了“solver 成功、最终真实残差失败”的实例；
该模型被拒绝，而非修复或接受。normalized formulation 的原始兼容性缺陷、理论
residual floor、归一化前后压力漂移、估计/真实残差和舍入误差对照继续完整保留在
[前置 forward 验收](../conservative_acceptance/VALIDATION_2026-12-03.md)及其引用的历史数据中。

## 拒绝路径与回归

两个 build 均验证：single-cell Q2/Q1、normalized+新目标、其他目标、存在 material
reference chain 的 compute-profile sampler、无 gauge、未验收的高阶离散，以及
大压力偏移导致的真实残差失败。single-cell 限制避免将额外压力零模当成单一规范模式。

最终相关回归 filter 在两个 build 均为 **24 cases / 1287 assertions**；
conservative 专用测试 serial 为 **2 cases / 70 assertions**，MPI-2 每 rank
**2 cases / 40 assertions**。原回归测试源码不变。

## 已开放与尚未解决

已开放：用户主动选择 conservative 空间离散后，原生 velocity misfit 的瞬时伴随和
独立物理 P0 控制 API。要求至少一次均匀细化的原生 Q2/Q1 box、独立 Function reference、
冻结系数、固定网格、闭合齐次不可穿透边界，以及 surface/volume gauge。

不在本次验收内：CBF/geoid/pressure objective、非线性与时间演化、其他边界条件、
hanging/periodic/曲面刚体零模、参考 sampler 参数反演、材料输入链和优化器自动接入、
大密度对比下网格无关预条件性能。详细架构及选择依据见 [设计](README.md)和
[decision log](DECISIONS.md)。旧暂停记录与部分实验保留为历史，不能代替本次完整结果。
