# 原生 forward 的离散伴随一致性调查

**后续实施入口：** 用户最新要求优先获得可运行的 instantaneous compressible
adjoint。实现及验收见 [native prototype](instantaneous_prototype/README.md)。
右零模成因及一般化代表解 pullback 已降为 conditional debugging；本调查的旧
“未实现/待调查”结论作为阶段历史保留，不再作为当前阶段的强制前置任务。

## 最新决定与范围

本记录替代此前“先修复所有球壳 forward 问题再推进 adjoint”的阶段门槛。
**暂不新增曲面 CBF forward discretization。** 原生 pressure normalization、CBF、
normal trace 写入和 solver 保持原样；压力梯度/高阶积分原型及几何求积调查作为
独立 forward 数值方法研究保留，不自动成为 adjoint 的前置条件。

本轮实现与修改仅在 benchmark/诊断及文档中，未扩大生产 workflow 范围。
此前已加入的体积密度球谐原语不变，Cartesian M3a/M3b 的科学源码与 regression
fixtures 不变。历史报告、失败数据保留；下文明确纠正一处审计符号错误。

大多数 Stokes 实验沿用已批准的 conservative reference-density mass baseline，
保留原生三点 pressure coupling；这不等于重新验收原始 normalized mass formulation。
另设 normalized mass 的固定状态观察图对照。归一化/CBF 的独立算子测试不要求
Stokes 方程已求得可靠解；它们不证明完整 Stokes solution-map 的伴随已成立。

## 1. Pressure normalization 可以直接进入 computational graph

固定网格和规范，令 f 是**实际原生求积**得到的压力均值功能，n 是对应的常数
压力向量。连续 Q1 pressure 的当前配置下，fᵀn=1。实际状态操作为

    N(x) = x + n (p_target - fᵀx)
    DN v = v - n (fᵀv)
    DNᵀ z = z - f (nᵀz).

surface 规范的 target 是 `surface_pressure`，volume 规范的 target 是 **0**。
不能把 surface target 套到 volume 模式。若 target 日后作为控制，其额外 pullback
是 nᵀz；当前 target 固定。

`adjoint_consistency/normalization_audit.h` 实现了独立状态算子 prototype：
forward 直接调用已有 `SimulatorAccess::normalize_pressure`，未复制替代 native
forward；transpose 使用已有 `pressure_mean_functional()` 的实际 quadrature。
当前覆盖固定 uniform mesh、continuous non-melt pressure；不是所有 FE/melt 模式的
通用实现。源码依据：`source/simulator/helper_functions.cc:737`、
`source/simulator/simulator_access.cc:958`、`stokes_assembly_access.cc`。

这与“为求解 Kᵀλ 而人为投影 RHS”不同：DNᵀ 是实际 forward 状态操作的链式法则，
没有改动原始 b、K 或原始兼容性诊断，也不保证所得 seed 对 K 的真实右零模正交。

若物理坐标 x=S x_hat（pressure block 乘 s_p），则
`D N_hat=S⁻¹ DN S`，其 transpose 按相反顺序应用。
当前 pressure-only rank-one 操作与统一 block scaling 交换；测试验证了 0.1、2.3、10
的坐标链，不能据此忽略一般 state/material/scaling 的其他路径。

第一批 Debug/Release 共 16 个 native 算子 case：no-slip/free-slip、MPI1/2、
surface/volume；native forward 与 affine reference 最大差 8.12e-15，dot-product
误差为浮点精度，native JVP/VJP 中心差分误差分别不超过 3.83e-9 / 1.02e-8。
这里包括 h=1e-6 的消差误差；不能将其当成 Stokes residual 或 solver floor。
另有 refined shell 的组合图检查，见第 3 节与归档。
另一个 normalized mass 固定状态 case（Release/MPI2）也通过了 normalization、
trace 重放和 volume-loss 检查；它没有求 primal，不构成 normalized solver/逆算子的验收。

## 2. 必须区分 normalization 与前面的 solver selection

完整依赖是 `m → S(m, initial_guess, solver_config) → N → H`。
本轮确认 DNᵀ 可实现，但没有宣称 `D S` 已实现。

若 K 的实际右零向量是 r，而 r 不是 n，则一般 `DN r != 0`。
因此，仅有 Kx=b 和后续常数 pressure normalization 不足以描述原生 solver
选择哪个代表解。它不意味着固定算法必然不可靠：实际算法可以在初始猜测、
partition、preconditioner、stopping rules 固定后定义具体可复现的 map。

原生求解器从 `old_solution` 建立 current linearization/initial guess，并先
denormalize；外层是 flexible GMRES，压力 preconditioner 使用有限容差的加权
mass-matrix CG。其选择规则不能直接假设为最终 surface/volume mean。

小球壳 native 实测（s_p=2.3，原矩阵/RHS 完全不变）：

| 检查 | 结果 |
|---|---:|
| 相同初始猜测，两次 native pre/post 重复差 | 0 / 0 |
| 初始物理压力平移 | 0.1 |
| pre-state 系数差范数 | 0.532497 |
| post-normalization 系数差范数 | 1.13804e-5 |
| post velocity 系数差范数 | 5.74908e-6 |
| pre 差偏离实际右零模的误差 | 2.22e-14 |
| post 差与 DN(pre 差) 的误差 | 1.69e-15 |

这些是系数范数，不是空间 L2 误差。另一个 pressure-sensitive seed 经 DNᵀ 后
与真实 r 的 pairing 仍为 -2.85e-4。不能再悄悄把这个分量从 RHS 删除。

结论：**现有“post-state 是 Kx=b 解、右模是常数 pressure”的 transpose 封装不能
原样用于此曲面 case。** 下一步需要记录/刻画实际 pre-solver selection 并反传，
或验证一个与 native solver 真正一致的 augmented contract，或对实际迭代图求导。
仅存一个 pre-state 或随意补一条 gauge row 都不足以证明控制导数正确。
这是目前未完成的 adjoint/solver-map 建模工作，不是必须修改所有 forward 求积的证明。

初次初始猜测探针仅改了 `solution`、未改实际读取的 `old_solution`，没有控制到
solver input；该无效探针保留。上表使用修正后同时设置两个初始容器的独立 case。

## 3. 固定规范的原生 CBF 可以求导，无需 H 自身 gauge invariant

对当前 native implementation，简写为

    t = M⁻¹ R(u,p,m)
    z_i = -n_selected,i · t_i - mean_boundary(p)
    d_i = rho_i - rho_exterior,b
    h_i = z_i / (d_i g_i).

surface/CMB 的外部密度不同，**原生两者都使用 inside minus exterior**；CMB 的
负 contrast 不能未经补偿地翻号。这里省略了默认关闭的 backward-advection sign。

固定 geometry/mass-mask/selected trace 后，R、M⁻¹、mean 和采样都能逐边反传。
例如

    δh_i = -(n_i·δt_i + δmean_b)/(d_i g_i) - h_i δrho_i/d_i
    bar_t_i = -bar_h_i n_i/(d_i g_i)
    bar_rho_support,i = -bar_h_i h_i/d_i.

mean 的 covector 必须通过实际 mean functional transpose 回到 pressure；
raw residual 还要反传 velocity、pressure、volume rho、viscosity 和 compressible
strain correction。material sampling/pullback 与控制空间分开。
上述推导不要求 Hn=0，也不应把 native H 的非零常数压力响应强行改成零。

native H 单独的 pressure-shift derivative 约 0.01547967，是它实际的离散导数。
真实组合 `H(N(x))` 则在 x 输入加常数 pressure 后保持不变：Debug/Release、MPI2、
surface/volume 的 native 组合输出差最大约 1.31e-15。
故意省略 N 的 mutation 被检出。没有新增/替换 CBF recovery。
这不等于改变 solver initial guess 后输出必然不变：S 会把初始扰动转成 r，
而 DN 不一定消掉 r；这是第 2 节的独立问题。

**完整曲面 native CBF 的 state/material JVP/VJP 尚未实现和验收。** 现在已完成的
是 normalization 原语、组合压力方向检查及下面的 trace/denominator edge。
不要把这些局部通过称为完整 reduced-objective Taylor 通过。

## 4. 实际 shared-node trace：固定分区可复现，跨分区 map 不完全相同

`native_trace_audit.h` 严格复现 native 的 cell/face/support 顺序，给每次实际
insert 序列的候选写入编码 tag；记录选中的 CellId/face/q，验证重放与真实 cache。
它不采用新的 canonical face、平均法向或 owner 规则来替换 native forward。

Release MPI1/2/3 和 Debug MPI2，每个 partition 重复 8 次：tag 选择完全相同。
原生 CBF 重放误差约 1.39e-17。对该记录路径的 traction/denominator edge，
JVP–VJP dot 误差不超过 3.42e-13，实际 insert 克隆图的 FD 误差不超过 3.63e-9。
该 edge 包含 Q1 density 支持点 pullback；它不是完整 raw CBF VJP。

当前 Trilinos 后端的数据与“各 rank 最后本地候选、共享节点最高 rank 候选”相符。
这只是本次后端/配置的观测，不应硬编码成其他 MPI/backend 的 API 保证；
正式反传应使用实际 trace tape，并在 mesh/repartition 变化时失效重建。

相同固定状态、相同物理 synthetic nodal traction 下：

| partition 对照 | 选中面变化节点数 / 1540 | synthetic h 最大差 | native 固定状态 h 最大差 |
|---|---:|---:|---:|
| MPI1 vs MPI2 | 69 | 4.60e-7 | 6.06e-10 |
| MPI1 vs MPI3 | 101 | 5.73e-7 | 6.06e-10 |

因此不能声称跨 partition 是同一个完全相同的离散 map；差异已与 primal solver
噪声分离。**但固定 partition 的实际路径可记录、可复现、可反传。** 若 inverse
要求严格 partition-independent 语义，这需要单独处理 forward trace contract；
不应把它与当前 fixed-partition VJP 是否正确混为一谈。

初次 tag 重放因本审计把 CMB contrast 写成 exterior-inside 而失败；该问题已修正，
失败文件保留为 adjoint/audit implementation issue。此前 native pressure-shift 结果
直接调用原生后处理，不受影响。旧 candidate CSV 的 CMB 值有此符号错误；其 normal
trace 和候选跨度的绝对值不变，但不能把旧 candidate 值当成 native h 参考。

## 5. 分类与真正 blocker 的判断

| 发现 | 分类 | 对当前 adjoint 的含义 |
|---|---|---|
| 曲面三点求积/分部积分缺陷 | forward accuracy issue | 对实际矩阵求导即可；不自动要求更换求积 |
| normalization 放大 Kx-b 残差 | forward accuracy；若误把 post 当 root 则也是 adjoint implementation issue | 分开记录 S 与 N；保留原始残差诊断 |
| native CBF gauge dependence | forward accuracy / observation 定义 | 固定规范下可微；严格保留非零导数，再接 DNᵀ |
| free-slip 只在 manifold 支持点约束、边界项非零 | forward accuracy / 离散边界语义 | 对实际约束 E 和矩阵反传，不假设省略项为零 |
| normal 多迹 + insert 在不同 partition 选面不同 | forward determinism / partition-semantic issue | 当前 partition tape 可反传；不能宣称完全 partition independence |
| K rank deficient，而 solver 代表解选择未建模 | equation-only map 的 well-posedness/描述缺口；实际算法导数的 implementation issue | 必须刻画实际 S，不能任意指定 gauge 或投影 seed；尚未证明必须改 forward |
| 缺 normalization transpose、错误 CMB 符号、漏 strain/denominator 路径 | adjoint implementation issue | 修 graph/VJP，不能转移为 forward blocker |

只有真的无法定义可靠、可微 map 的 case 才阻断对应能力，例如 denominator 为零、
同一配置下不可复现且未能记录的选择、未定义材料导数或未处理的分支切换。
当前安全 contrast、固定 mesh/mask 的测试没有发现这种普遍阻断；未完成的 VJP
本身是待实现工作。若选择 equation-defined root map，原始 RHS 真正不兼容则
不能声称 F=0 可逆；若研究实际迭代算法 map，须明确另一个求导合同，不能暗改 RHS。
此前 normalized formulation 的真实残差/floor 资料继续保留，不因本轮算子测试而洗白。

## 6. M3c-volume 独立进展与后续实现顺序

在此前 96 项 physical-density VJP 检查之外，本轮新增非零 coefficient observations、
weighted squared-loss seed 和 observation-only Taylor：第一批 16 case，每 case 三个
步长，最大 FD 误差约 5.04e-16，Taylor order 约 2.0000000000。
另有 refined 组合 case。具体密度 law 明确与 Stokes state 无关，因此该 direct map
可独立求导，不需要先解决 S 的 state adjoint。测试未在每个扰动重新求 primal，
也未开放生产 volume objective 或完整 reduced workflow；这些界限写入 JSON。

接下来按用户的新顺序：
1. 将已验证的 N/DNᵀ 接入实际 pre/post state graph，独立记录 solver-selection
   合同；不再用 post-state 的 Kx-b 误差一刀切阻断所有 state-independent 观察。
2. 继续 native CBF 的 raw residual/mass/mean/material 完整 JVP/VJP，使用记录的
   native trace，在固定规范/partition 对真实 native FD 验证；不要求原生 H gauge invariant。
3. 体积 geoid 的目标/控制接口可独立推进；surface/CMB geoid 仍待对应 native
   graph 和 adjoint 验收，不再把“修好全部 forward accuracy”当作统一前置条件。
4. 所有新的 forward numerical methods 保留为独立研究，曲面新 recovery 暂停新增。

代码入口在 `adjoint_consistency/`，统一实验驱动暂复用 `m2_shell/run_case.py`。
原始输入/数据在 `/tmp/aspect-m2-shell`；本轮归档见 `native_graph_validation_2026-12-03/`。
旧 `shell_checkpoint_2026-12-03`、`m3c/density_validation` 等历史 source epochs 不覆盖。
