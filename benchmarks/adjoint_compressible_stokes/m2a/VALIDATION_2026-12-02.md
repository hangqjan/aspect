# M2a 实施与验证记录

日期：2026 年 12 月 2 日。分支：`adjoint-compressibility`。
提交基线：`f8928cc5b078a45588024a671ec50310389eafaf`。代码保留在工作区。

## 结论与阶段状态

M2a 的矩阵、转置、约束消元、左右零空间、RHS 全局映射和压力规范诊断已建立并通过独立检查。
**面向一般非静水载荷的生产兼容性门槛未通过。**
实际隐式参考密度离散系统存在可复现的非零左零空间 RHS 分量；因此本阶段没有接通可压缩生产伴随，
没有把原始方程替换为投影方程，也没有继续假设原始系统存在精确的受规范约束逆。
现有 instantaneous workflow 的不可压缩准入检查保留。

## 实现

1. 将 `source/simulator/solver.cc` 原有 `internal::StokesBlock` 声明和实现原样移到
   `include/aspect/simulator/solver/stokes_block.h` 和对应 `.cc`。
   生产求解器与诊断共用同一个两块矩阵作用实现，包括真正的 `Tvmult`。
   该视图不拥有矩阵，不执行压力归一化、零空间投影或逆求解。
2. `StokesAdjointSolver` 增加只读 assembled linearization 视图，以及显式 assembly-only 诊断入口。
   视图包含矩阵、实际 RHS、当前约束、参考状态、分块分区、压力缩放、体积及 compatibility 信息。
   下一次组装或网格/约束变化使其失效；存储矩阵中的约束 dummy 行仍然存在。
3. 诊断入口仅允许既有 `no Advection, no Stokes` 模式、固定网格、未平均材料、连续压力与已知 Picard 物理项。
   通过 M1b 的实际 assembler 能力检查拒绝未建模项，拒绝压力/应变率依赖的黏度和密度元数据。
   ASPECT 在该模式下故意返回 NaN 压力缩放并省略 Stokes 稀疏耦合，因此诊断显式接收正的缩放，
   构建标准 Stokes 稀疏结构，再调用原始 `assemble_stokes_system()`。
   它留下新组装的诊断缓存，不运行预条件器或求解器；生产伴随流程不调用此入口。
4. 测试插件导出实际存储矩阵，并在独立 Scratch/CopyData 中重新执行实际初始化的 forward assembler。
   Python 从 raw 矩阵和独立自由度嵌入矩阵构造 `E^T Kraw E`，对照实际存储矩阵的自由主块。
   dummy 行从所有秩、零空间和 bordered inverse 分析中删除。
5. Python 直接用稠密矩阵转置和 SVD 构造 oracle，未使用候选 `Tvmult` 构造参考。
   另调用真实 forward RHS compatibility 和压力归一化，在独立积分的 functional 下核对它们的映射。

## 构建与覆盖

Debug、Release 核心及匹配插件均编译、链接通过，使用 `-j 6`。
两套构建分别执行 26 个算例，共 52 个实际组装，且各通过 1193 项独立数值检查。

- 2D：`2×2`、`4×4`、`8×8` 网格；3D：`2×2×2` 网格。
- 不可压缩、可压缩应变但常参考密度、隐式变参考密度。
- `rho0=exp(beta*depth)`，`beta=0 / 0.2 / 0.8`。
- 静水与非静水实际浮力 RHS，压力 RHS 为零。
- 压力缩放 `0.1 / 2.3 / 10`，surface/volume 规范，非零 surface pressure `1.7`。
- MPI 单/双进程；初始自适应网格含 14 条非平凡约束关系。
- 最大系统为 659 个 Stokes 代数自由度、531 个独立自由度。

| 独立检查 | 两种构建的最大缩放误差 |
| --- | ---: |
| 实际矩阵作用、转置、加法、残差、点积 | `2.228e-15` |
| `E^T Kraw E` 与自由主块 | `1.704e-17` |
| 真实 RHS compatibility 映射 | `9.653e-17` |
| 真实仿射压力归一化 | `1.495e-16` |
| 去缩放后物理矩阵的 scaling/MPI 对照 | `1.504e-17` |
| 包括 bordered solve 的全部检查 | `1.354e-10` |

所有算例均恰有一个压力右零模式和一个左零模式。26 对 Debug/Release 去缩放后的物理矩阵在本机导出精度下相同。
bordered 检查包含兼容载荷、故意添加左零分量的不兼容载荷、规范不变种子及一般种子、转置逆对偶性和规范变化。
非零 multiplier 被显式验证，不能用小 augmented residual 代替原方程可解性检查。

## 兼容性阻碍的独立证据

代表性二维模型使用 Q2/Q1、单位正方形、全边界 no-slip，材料完全冻结于位置：

```text
eta(x,z) = 1 + 0.2 cos(2 pi x) sin(pi z)
rho(x,z) = 1 + 0.1 [sin(2 pi x) + 0.7 cos(2 pi x)] sin(pi z)
rho0(depth) = exp(0.8 depth)
gravity = -e_z
```

对 `2×2` 网格、`s_p=2.3` 的实际自由矩阵：

- 正确右零模式是常压力；左零模式的速度分量范数约 `3.393e-4`。
- 直接把 `rho0_h` 放在 pressure-only 左种子中不构成零模式：
  `||K^T rho0_h|| / (||K||_F ||rho0_h||)` 约 `9.156e-5`。
- 真实 RHS 的相对左缺陷 `|L^T b|/||b||` 约 `1.114e-6`；对应实际 bordered multiplier 约 `-2.771e-7`。
  左基方向的符号任意，不影响兼容性结论。
- 把 `K` 当作 `K^T` 的探针误差约 `3.027e-2`；检查确实能区分非对称算子。
- 同矩阵下将材料密度改为常数的静水对照，实际 RHS 缺陷回到约 `6.9e-16`。
- 真实压力 RHS 为零，ASPECT 的 pressure-only RHS 修正对该实际 RHS 没有作用。

为排除压力行缩放造成的欧氏范数变化，另外使用
`K0 = W^-1 K S^-1`、`b0 = W^-1 b`，并将 `W^T L` 重新归一化为物理左基。
去缩放后的相对缺陷如下：

| 网格/设置 | `|L0^T b0| / ||b0||` |
| --- | ---: |
| 2D `2×2`，beta=0.8 | `4.844e-7` |
| 2D `4×4`，beta=0.8 | `6.897e-9` |
| 2D `8×8`，beta=0.8 | `3.895e-11` |
| 3D `2×2×2`，beta=0.8 | `4.439e-7` |
| 2D 含悬挂节点，beta=0.8 | `1.609e-7` |

改变缩放、MPI 分区或压力规范后该物理缺陷仍一致。网格加密减小误差是本组模型的观测，
不构成一般载荷在任意有限网格上满足精确兼容性的保证。

对于单位正交左基 `L`，任何原始解候选的残差范数都有下界 `||Kx-b|| >= |L^T b|`。
因此，仅换用正确转置或更强预条件器不能消除这里测得的不兼容性。

## 全局映射与后续设计约束

连续压力情形下，实际压力 RHS 修正为
`Pp = I - v 1^T / V`，对应转置是 `I - 1 v^T / V`。
这些非正交映射已用非零合成压力 RHS 对照真实 forward 方法验证。
它们通常不是完整混合矩阵左零空间的投影，特别是左基含速度分量时。

实际压力归一化独立验证为仿射映射 `p -> (I-n c^T)p + offset`；
surface 规范保留 `1.7*n` 偏置，volume 规范偏置为零。
应对线性部分使用 `I-c n^T` 的转置，不能把偏置当作导数。

下一步需要先明确离散 forward 问题：继续采用原始可能不兼容的方程时，必须定义可验证的残差容限与准入；
或者明确引入投影/增广问题，并把该选择及其参数导数一起纳入 forward/adjoint；
或者研究新的兼容离散连续性形式，并重新验证其与原 ASPECT 的关系。
这些是不同的数学问题，不能由求解器内部静默替换。
M2b 的生产转置逆、最终 reduced gradient、CBF/geoid 和时间反演接入尚未完成。

## 回归、拒绝测试与归档

Debug、Release 原有 adjoint/initial-temperature/geoid 回归各通过 24 个测试、1287 条断言。
另运行 8 组真正的 forward 求解及 M1b 交叉检查（Debug MPI1、Release MPI2；各含 2D/3D 和不可压缩/隐式可压缩），
共 240 次实际 forward assembler 系数差分，最大误差 `4.836e-10`。
诊断入口拒绝零、负、NaN 缩放与材料平均化，四组预期失败均通过。

`validation/metadata.json` 保存源码 SHA256、构建环境、跨构建对照和回归结果。
`summary-debug.json`、`summary-release.json` 保存最终逐项检查与兼容性数据。
`oracle-*-final-audit.log` 是对原始矩阵导出执行最终 Python 检查的记录；
`oracle-*.log` 保留实际 ASPECT sweep 的运行记录。
最小非静水算例的完整矩阵和参数保存在 `tiny_implicit_matrix.json` 与 `tiny_implicit_case.json`，
其余较大矩阵与模型输出位于 `/tmp/aspect-compressibility-m2a/`，可用 README 命令重新生成。

Debug 测试插件关闭 deal.II 的平台堆栈展开，以避免本机 macOS symbolizer 的异常开销；
数值断言、错误诊断与失败退出仍然有效，生产异常处理未修改。
已有工作区注释和其他实验文件均保留，未提交或推送。
