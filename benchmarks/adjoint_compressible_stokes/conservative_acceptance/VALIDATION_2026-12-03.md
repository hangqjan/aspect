# 可选 conservative reference-density 离散：前置验收记录

日期：2026 年 12 月 3 日。分支：`adjoint-compressibility`。
用户明确选择新增可选 conservative 离散；原 normalized 默认不变。
本记录对应分布式 M2b、生产 M3a 接入之前的 forward/局部导数/诊断转置验收。

## 参数、方程与实际代码路径

```text
subsection Formulation
  set Formulation = custom
  set Mass conservation = implicit reference density profile
  set Reference density discretization = conservative weak form
end
```

新参数默认 `normalized`，是空间离散选择，不改变时间或 Picard 的隐式处理。
正参考密度下，连续方程 `div(u)+grad(log rho0).u=0` 与 `div(rho0 u)=0` 等价。
一般有限元空间中 `rho0 Q_h != Q_h`，故用相同压力空间测试这两式并不产生相同离散方程。
该数学区别及用户选择依据记录于 `DECISIONS.md`，原两份调查报告和原型数据保留。

正式实现的 base assembler 在 conservative 模式下省略 normalized divergence 块；
新的 `StokesConservativeReferenceDensityTerm` 独立负责完整的
`D_c,ij = s_p int rho0 grad(q_i).phi_j`。
动量应力（包括实际可压缩修正）、压力梯度和浮力载荷保持原职责。
正式实现不使用原型的 cancel/add 方式，也没有新增 RHS projection 或 residual correction。
验收插件只读取实际 native assembler 和矩阵，未替换它们。

`StokesConservativeReferenceDensityTerm` 有独立的 exact-type 清单条目和 VJP factory。
其参考密度 covector 是 `s_p grad(ell_p).u JxW`，depth-derivative covector 为独立边。
`StokesResidualCotangent` 增加 pressure gradient；需要此边时，未填充的默认 NaN 会报错，且不提交部分导数。
normalized 的 ratio/depth 导数路径保持独立。

## 构建与回归

Debug、Release 核心及验收插件均编译、链接通过，使用 `-j 6`。
两种构建分别执行：

| 检查 | 结果 |
| --- | --- |
| 原有 adjoint/initial-temperature/geoid 回归 | 24 个测试、1287 条断言通过 |
| 新 conservative VJP 与串行 gauged transpose 单元 | 2 个测试、70 条断言通过 |
| 新单元 MPI2 | 每 rank 40 条局部 VJP 断言通过；串行逆测试明确跳过 |
| 实际 forward 验收 | 每构建 42 组，共 84 组 |
| conservative 真实残差验收 | 每构建 25 组，全部合格 |

原有测试源文件未修改，归档中校验了此前 M1b 记录的测试指纹。
新增 inverse 单元使用具有已知解析答案的非对称混合矩阵，检查 raw 压力种子对应的非零规范乘子、
经规范转置映射后的零乘子，以及 `0.1/1/7` 压力缩放；没有用待测逆生成参考答案。

默认参数与显式 `normalized` 的实际矩阵、RHS 完全相同。
与此前 normalized 反例归档相比，矩阵误差为零、RHS 相同。
与此前 conservative 研究原型相比，正式 native 矩阵的相对差约 `1.922e-17`，RHS 相同。

七组准入拒绝测试通过：错误 mass approximation、非瞬时结束时间、材料平均化、direct solver、
非闭边界、迭代求解模式、压力依赖材料。Melt/Newton 还有公共 assembler 分派前的显式拒绝，
避免这些后端绕过普通 Stokes 分支的检查。

## 原 normalized 反例：三个残差与大压力漂移

原 normalized 算例仍保留不兼容诊断，未通过修正载荷把它们变成合格状态。
单位方形 `2×2`、参考剖面 `exp(0.8 depth)`、非静水载荷幅度 `0.1`、`s_p=2.3` 的结果：

| 请求相对容限 | 实际绝对容限 | FGMRES 记录残差 | 最终独立真实残差 |
| --- | ---: | ---: | ---: |
| `1e-4` | `2.487e-5` | `4.673e-6` | `4.673e-6` |
| `1e-6` | `2.487e-7` | `5.496e-8` | `2.768e-6` |
| `1e-8` | `2.487e-9` | `8.751e-11` | `2.928e-6` |
| `1e-10` | `2.487e-11` | `1.280e-13` | `2.446e-6` |

理论左零空间 residual floor 约 `2.771e-7`。各进程均返回成功，但较严格的三次最终残差不合格。
其中 `1e-8` 算例归一化前最大压力约 `9.401e9`、真实残差约 `2.457e-6`；
归一化后最大压力约 `2.719`、真实残差约 `2.928e-6`。
失准已存在于归一化前，不能把问题全部归因于压力规范。

对有限精度计算左基使用可靠界
`||Kx-b|| >= |Lhat^T b| - ||K^T Lhat|| ||x||`，而非忽略巨大状态范数的影响。
归一化前该界可能退化到零；最终规范下仍接近上述 floor。
每构建共有 7 个原 normalized 状态“返回成功、最终真实残差不合格”，均明确标记，未计入 conservative 合格结论。
这些状态不能被后续 adjoint 工作流默认为有效 primal 状态。

## 两种离散的制造解网格收敛

采用相同 continuum 制造解和真实浮力载荷，未使用附加 RHS、RHS projection 或 residual correction。
质量通量来自多项式流函数，符号推导验证 `div(rho0 u)=0` 及水平动量恒等式。
密度由垂直动量得到，黏度固定为一。压力采用真实 surface mean 规范。
二维网格 `2×2 / 4×4 / 8×8`；三维为沿 y 外推的 `2×2×2 / 4×4×4`，前后面不可穿透 free-slip。
所有制造解状态通过实际请求的真实残差验收；另有 conservative MPI2 对照。

该反射对称制造解有意提供兼容且非零流动的 normalized 家族，使网格比较不依赖修改方程。
它不否认另行保存的非对称载荷反例。误差采用独立六点 Gauss 积分。

二维误差如下（强质量误差为 `||div(rho0 u_h)||_L2`）：

| N | 离散 | 速度 L2 | 压力 L2 | 强质量误差 | 保守弱矩向量范数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 | normalized | `1.200e-3` | `2.038e-2` | `1.492e-2` | `2.822e-4` |
| 2 | conservative | `1.198e-3` | `1.994e-2` | `1.483e-2` | `2.342e-13` |
| 4 | normalized | `1.441e-4` | `3.803e-3` | `3.378e-3` | `1.849e-5` |
| 4 | conservative | `1.434e-4` | `3.797e-3` | `3.374e-3` | `3.292e-11` |
| 8 | normalized | `1.785e-5` | `8.927e-4` | `8.097e-4` | `1.002e-6` |
| 8 | conservative | `1.781e-5` | `8.925e-4` | `8.095e-4` | `4.230e-11` |

最细两级的 normalized/conservative 阶分别为：速度 `3.013/3.009`，压力 `2.091/2.089`，强质量 `2.061/2.059`。
三维两级对照相应约为速度 `3.057/3.062`、压力 `2.422/2.393`、质量 `2.143/2.135`。
驱动对速度阶大于 2.7、压力及质量阶大于 1.8 执行验收断言。

保守弱矩是实际积分形成的 `s_p int rho0 grad(q_i).u_h` 系数向量，使用欧氏范数，
不是跨网格同一空间的 L2/Riesz 范数。Conservative 的该值受线性求解容限控制，不能从其细网格平台估计 FE 收敛阶。
常数测试对应 `sum_i grad(q_i)=0`，所有算例常数测试和的绝对值小于 `4e-18`。
两种离散的全域强散度积分也接近舍入量级，因为闭边界迹本身保证总通量为零；
因此，仅检查总量不能替代其余压力测试函数的离散守恒检查。

![制造解收敛与保守弱矩](validation/manufactured_convergence.png)

## 实际左右零空间

每个实际自由矩阵均由独立 SVD 确认左右零空间维数各为一。
最大自由系统为三维 1350 个未知量，最小非零奇异值相对间隔仍大于 `4.5e-6`；秩阈值为 `1e-11`。
完整左右向量、奇异值及自由指标均逐算例保存。
Conservative 的左模式在速度块上为舍入量级，pressure-only 常数模式与实际矩阵一致；
normalized 变剖面仍有混合左模式。例如二维制造解 N=2、4、8 的左速度块范数约为
`3.155e-4 / 2.660e-5 / 1.974e-6`。
没有把插值参考密度当作精确离散左基。

## Native VJP、压力缩放、规范与转置

实际初始化的 native assembler 在独立 Scratch/CopyData 中重组装残差，
参考剖面参数方向 `rho0=rho_star exp(beta*depth)` 的局部 VJP 与实际残差差分对照最大缩放误差约 `3.332e-12`。
Conservative 没有使用 normalized 的 `rho0_depth/rho0` 导数公式。
全局 frozen-buoyancy 家族的参考参数中心差分在步长 `0.004` 时相对误差约 `6.62e-8`，
一阶修正 Taylor 余项呈二阶下降；线性浮力幅度方向相对误差小于 `6e-11`。
制造解家族会同时调整载荷，未把它误用作参考参数的全局梯度测试。

`solve_gauged_stokes_transpose_diagnostic` 是真实 C++ 实现的只读串行 bordered 转置逆：
验证实际常压力左右模式、`F^T n_p=1`、齐次约束与尺度，再检查独立真实 augmented residual。
它与 Python 独立转置/稠密参考的最大差约 `2.434e-15`。
Surface/volume functional 使用实际积分；物理 pressure seed 先经规范转置，再施加变量缩放。
单元另验证未经规范投影的 raw 种子对应非零规范乘子。
压力缩放 `0.1/2.3/10`、参考密度整体乘三、MPI1/2 均有对照。
串行逆明确限制最多 1000 个 Stokes 代数自由度；更大矩阵只用于独立 oracle，不冒充分布式 M2b。
原 legacy 对称伴随逆显式拒绝 conservative 模式，避免误用 primal 逆代替转置。

## 数据、决策与后续边界

`validation/cases/` 完整保存 84 组精确输入、日志、solver histories、native checks、
归一化前后矩阵/状态（gzip）和实际左右零空间。
`metadata.json` 保存全部压缩快照的原始/压缩 SHA256、源码指纹、默认行为对照及跨构建检查。
数据不依赖临时目录长期存在。旧 normalized/conservative 研究数据未被覆盖。

当前前置验收通过。下一阶段是分布式 M2b 和 M3a velocity objective；两者尚未启用。
此阶段只支持已列出的 frozen-coefficient、fixed-mesh、closed impermeable 瞬时包络。
保守模式的悬挂/周期约束、一般非外推三维收敛、复杂几何/高对比度、非线性、历史依赖、
其他边界条件、CBF/geoid 均保留独立门槛。
生产 M3a 还需 forward-state 真实残差证书、控制空间/Riesz、加性/log 材料完整 reduced Taylor。
没有提交或推送。
