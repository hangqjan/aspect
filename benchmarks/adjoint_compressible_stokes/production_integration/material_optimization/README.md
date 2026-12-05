# 第八批：材料参数接口与 ASPECT 进程内 ROL 优化

日期：2026-12-05。基线为 `f417eb9d6` / `instantaneous-compressible-framework-v1`。
本批沿用已经验收的 conservative forward、native normalization/CBF/geoid、transpose solver 与
material VJP，补齐参数更新和优化器之间的工程接口；没有新增数学功能或 forward discretization。

## 实现与方程

在原有 `adjoint/optimization` 模块增加两个职责：

- `MaterialParameterControl<dim>` 是材料模型可选的 capability。它声明固定的参数名与坐标、读取/原子更新参数、将 typed physical coefficient dual 显式回传到材料参数。
- `MaterialParameterOptimization<dim>` 管理参数、Euclidean ROL 向量、bounds、Lin–More/L-BFGS、callback cache 和日志。Manager 继续是唯一 PDE evaluation façade；优化器不拥有任何 Stokes、CBF 或 geoid 导数实现。

数学图为

```text
m → η(m), ρ_body(m) → conservative Stokes → native N → native CBF / geoid → J
                       ↑ 原有正演                   ↓ 原有完整反传
material parameter pullback ← P0 viscosity / CG1 density coordinate duals
```

设材料参数化是 `η=η_base+Bη m`、`ρ_body=ρ_base+Bρ m`，则

`dJ/dm = Bηᵀ gη + Bρᵀ gρ`。

这里 `gη` 和 `gρ` 是包含 state、direct observation 和已验收 representative 项的 **coordinate
dual**。对它们再次乘 quadrature weights、pressure scaling、Nᵀ 或质量矩阵都会重复计数。
若材料采用 log-viscosity 参数化，provider 必须显式选择对应 log dual/参数链；本批 benchmark
验证 additive viscosity，不能自动宣称新的任意 log map 已验收。

参数优化使用 `m∈R^n` 的 Euclidean metric；它不是原 initial-temperature optimizer 的 FE L2 metric，
也不把 Q1 Riesz field 当作参数梯度。参数单位/尺度由 provider 定义；高维 FE controls 和其物理
metric、regularization、mesh-independent bounds 仍需另外设计。

## 主要文件及连接关系

| 文件 | 职责 |
|---|---|
| `include/aspect/adjoint/optimization/material_parameter_control.h` | 材料 parameter/update/pullback contract；同场 volume/boundary trace，明确实际 Q1 layout |
| `material_parameter_optimization.h` 与对应 `.cc` | 可选参数组、ROL first-derivative driver、精确坐标 cache、evaluations/accepted/final journals |
| `source/adjoint/optimization/material_parameter_manager.cc` | 参数安装、ScopedSimulatorState、强制材料系数重组装、既有 workflow 调用和 typed control pullback |
| `include/aspect/adjoint/core/manager.h` 与对应 `.cc` | 声明/初始化/parse/dispatch；默认 disabled，旧 instantaneous 和 initial-temperature 路径保持原入口 |
| `optimization_parameters.h` | 提取既有通用 bounds/tolerance 验证；保留原 initial-temperature 函数名和异常语义 |
| 本目录 `fixture.cc` | 合成材料与其显式 parameter map；独立 full-geoid truth export。无 loss、adjoint solve、物理 VJP、optimizer 实现 |
| `audit.cc` | 仅测试：A/B/A、非法输入、异常恢复和最终输出刷新 |
| `run.py` | PRM-only 18 组 Taylor 与三类 native ROL inversion；复用原 acceptance driver，Python 不执行优化算法 |

材料 capability 是显式 opt-in，不会把任意 material-model outputs 的 physical derivatives 冒充
完整模型参数导数。Provider 必须验证全部输入后再修改参数；参数更新不能改变网格、reference
profile、Stokes pressure scaling 或 frozen state dependencies。forward 的所有 quadrature/support
points 必须使用同一物理密度场；CG1 扰动连续本身不足以保证总密度 trace 正确。

Benchmark 的 Q1 参数 basis 在 forward provider 空间中采样；pullback 则在 workflow 传入的实际
`density_space` support points 上显式构造 basis。没有假设两个独立 DoFHandler 的 global IDs
恰好相同。P0 viscosity 通过实际 cell IDs/active-cell indices 和 coordinate dual 收缩。

## 回调、状态与异常生命周期

每次参数评估使用已有 `ScopedSimulatorState`。Manager 安装材料参数，显式设置 matrix 和
preconditioner rebuild flags（frozen state-dependency flags 不能发现参数变化），调用既有
`InstantaneousStokesWorkflow`，然后得到 loss 和参数 dual。普通 trial 退出时恢复全部已覆盖的
Simulator 状态与原材料参数；失败也恢复并清空失效的结果。

ROL 的 value/gradient 回调缓存精确相等的参数向量和 owned scalar/dual。近似相等不命中；不缓存
“可以直接恢复使用”的 rejected Simulator trajectory。Initial/Accept 事件与每次真实 evaluation
分开记录。最终参数再从 canonical origin 独立重算，并检查 value/gradient 与 callback cache
一致，随后提交实际 Simulator、材料和 typed outputs，供内置 `adjoint kernels` 输出。

这仍是受限即时 fixed-state 图；不是任意有历史材料模型/插件运行时状态的完整 rollback。
Provider 不能带未声明的参数历史依赖。测试中的 A/B/A、set rejection、dimension 和 NaN 审计验证
了该受支持 provider 的重放，不代表所有外部模型自动具备同样能力。

## 参数与运行

```text
subsection Adjoint
  subsection Instantaneous Stokes
    set Backend = serial native conservative
    set Frozen material state dependencies = true
    set Pressure scaling = 2.3
  end
  subsection Material optimization
    set Mode = optimize
    set Initial parameters = 0, 0
    set Lower bounds = -0.3
    set Upper bounds = 0.3
    set Maximum iterations = 100
    set Gradient tolerance = 1e-14
    set Step tolerance = 1e-14
    set Initial trust-region radius = 0.1
    set L-BFGS history size = 5
  end
end
```

`Mode = disabled` 为默认值；`evaluate` 仅求值/梯度并提交一次 fresh final 输出，`optimize`
在同一 ASPECT 进程中运行 ROL。空 `Initial parameters` 使用 provider 初值。bounds 可为一个
广播值或逐参数列表。仅接受一个 scalar objective；不能同时启动旧 initial-temperature optimizer。
多 objective 的正伴随计算仍可使用第七批 kernel 模式，不在本参数优化器中自动求和。

从仓库根执行（已有相同环境的 Release ASPECT build）：

```sh
cmake --build build-adjoint-release -j6
cmake -S benchmarks/adjoint_compressible_stokes/production_integration/material_optimization -B /tmp/aspect-integration-p8/fixture-release -DAspect_DIR="$PWD/build-adjoint-release" -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/aspect-integration-p8/fixture-release -j2
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 benchmarks/adjoint_compressible_stokes/production_integration/material_optimization/run.py --aspect "$PWD/build-adjoint-release/aspect" --plugin /tmp/aspect-integration-p8/fixture-release/libmaterial_parameter_fixture.release.so --output /tmp/aspect-material-reproduce --suite all
```

可直接交给 ASPECT 的完整示例：[density_inversion.prm](density_inversion.prm) 与
[mixed_inversion.prm](mixed_inversion.prm)。其 library 路径对应上述构建目录；在仓库根执行
`build-adjoint-release/aspect benchmarks/adjoint_compressible_stokes/production_integration/material_optimization/density_inversion.prm`
即可在单个进程内运行两参数反演，结果写入 `output-density-inversion/`。

所有材料参数、targets、objective/backend 选择均通过 PRM；driver 清除继承的 `PROTOTYPE_*` 和
`FRAMEWORK_*`，没有环境变量控制物理配置。OMP/BLAS 线程数仅限制测试资源。
fixture 仍是独立的合成材料 provider，不是新的生产材料默认模型。

## 输出和验收数据

- `material_evaluations.csv`：真实 callback evaluation，loss、Euclidean gradient norm、所有参数和参数 dual；
- `material_accepted.csv`：Initial/Accept 的 ROL iteration/event，区分 rejected trials；
- `material_optimization.csv`：final coordinates/dual、ROL status、iterations、projected norm、cache 计数及独立 fresh differences；
- `material_parameter_names.txt`：稳定参数编号/名称；`material_rol.log` 保留算法 stream（默认 verbosity=0 时可为空），退出 status 见 summary CSV；
- 既有 `adjoint_native_*` CSV/diagnostics：最终 accepted 参数的 typed FE duals 和完整 residual diagnostics。

原始文件、真实 PRMs、编译配置、失败/修正记录及压缩归档在本批验证目录；不删除或改写旧冻结
版本证据。18 组梯度仍使用原 `1e−9+1e−5|g|` FD 阈值和 Taylor order >1.8，不因新增参数链放宽。
反演同时检查参数 recovery、final loss 和 ROL status；仅低 loss 不能证明参数已恢复。

### 本批实际结果

| 验收 | 结果 |
|---|---|
| PRM-only 数值 suites | 137 次 ASPECT process；所有 final fresh value/gradient differences 为 0 |
| 原 18 组 reduced Taylor | 18/18；base loss 与 adjoint derivative 对第七批逐位相同；最小 order 1.8797345098，最大 FD error 2.1251e−11 |
| 非零参数点 `(0.06,−0.04,0.08)` | 第二 density basis 与三参数混合方向均通过；最小 order 1.99419，FD error 分别 3.696e−12、1.994e−12 |
| A/B/A、非法参数和异常恢复 | value/gradient bitwise 一致；Simulator/control 恢复误差 0；dimension/NaN/provider envelope 三类输入拒绝 |
| 新 optimizer 非法配置 | 10/10 明确拒绝；包括缺少 material capability、错误 backend、两个 objectives、无效 bounds、参数维数和温度 optimizer 冲突 |
| 活动上界 KKT | `m1=0.05`，`m2=−0.07303062408050737`；gradient_1≈−0.00403365，gradient_2≈2.396e−16；projected norm≈2.359e−16 |
| 真实 trial rejection | 困难 mixed 算例 92 evaluations、66 Initial/Accept events，即 26 个未接受 trial；最终恢复 `(0.12,−0.08,0.1)` |
| 默认 kernel 模式与旧回归 | native CBF/multi-objective 内置输出通过；Cartesian velocity/CBF 各 7 cases/3 derivative checks；natural pressure scaling 的 Cartesian MPI2 certificates 通过 |
| Release unit checks | 17 test cases / 1015 assertions，通过，含原 initial-temperature parameter validation |
| 冻结学习包 | 294 snapshots、44 framework files、4594 index entries 验证通过 |

三类常规 full-geoid synthetic inversion 的初值均为零：

| Controls / truth | ROL iterations | Initial/Accept events | Callback evaluations | Recovered parameters | Final loss | 最大参数误差 |
|---|---:|---:|---:|---|---:|---:|
| density / `(0.12,−0.08)` | 12 | 13 | 13 | `(0.12000000000000696,−0.08000000000001489)` | 6.7721e−30 | 1.4891e−14 |
| viscosity / `(0.1)` | 5 | 6 | 6 | `(0.10000000754942609)` | 2.6372e−24 | 7.5494e−9 |
| mixed / `(0.12,−0.08,0.1)` | 27 | 28 | 28 | `(0.11999999999853178,−0.08000000000010675,0.09999999240056409)` | 1.0385e−23 | 7.5994e−9 |

三者 ROL convergence status 均为 0。表中 Initial/Accept 包含初始点；困难算例中的 ROL
iterations 包括未接受 steps，不能直接当作 accepted iterations。这里改用 native ROL，不能要求
其历史与旧 SciPy L-BFGS-B 的 9 次迭代逐位相同；旧历史仍保持原样。
`evaluate` 模式没有实际运行 ROL，其 summary 的 ROL status/projected norm 占位字段不用于
判断收敛；应读取 loss 和 Euclidean gradient norm。收敛状态检查仅用于 `optimize` 模式。

完整 [18 组对照 CSV](validation_2026-12-05/gradient_table.csv)、
[accepted iteration CSV](validation_2026-12-05/inversion_iterations.csv)、
[三类完整 evaluations/accepted histories](validation_2026-12-05/inversion-summary.json)、
[trial rejection 与 active-bound 数据](validation_2026-12-05/extra-summary.json) 均可直接查询。
归一化前后真实 primal residual、solver estimated residual、raw/augmented transpose residual
在各 case diagnostics 和 Taylor 表分别保留；未引入 RHS projection 或 residual correction。

数值主套约 343 秒，test-tree 峰值 RSS≈209 MiB；较难混合优化及 KKT suite 约 83 秒。
Release 编译使用 6 个并行任务，测试使用单 OMP/BLAS 线程。资源数据仅描述本批进程树，
不将其当作历史 Codex/ChatGPT 客户端 80G 问题已经修复的证明。

校验归档、当前 source SHA 和第七批冻结 source：

```sh
python3 benchmarks/adjoint_compressible_stokes/production_integration/material_optimization/record_validation.py --verify
```

[metadata.json](validation_2026-12-05/metadata.json) 包含构建/运行 guards、source/binary/summary SHA；
`experiments.tar.gz` 保存 1771 个原始证据成员（文本成员再以 gzip 压缩），包含全部 PRMs、控制和
残差输出及编译/运行日志。验证脚本不解压落盘、不启动 PDE。需要从临时 runtime 重新汇总时，
使用 `record_validation.py --runtime <runtime> --output <new-directory>`，不能覆盖旧证据目录。

保留的设置/driver 失败：首次 smoke 的 PDE 已成功，但 Python 结果读取有 Path 拼接错误；
最初的拒绝测试误用了未配置 geoid observations 的 CBF 模板；首次 Cartesian launch 尚未编译
其 plugin，异常 symbolization 触发测试树内存上限。修正读表/输入/构建步骤后上述检查全部通过，
失败日志仍在归档中，没有放宽数学阈值或修改 production symbolization 行为。

## 保留的限制和后续工作

仍限定 serial MPI1、3D 原生球壳、fixed mesh、closed no-slip、Q2/Q1、≤3500 free DoFs、独立
Function reference profile、unaveraged frozen material dependencies、固定 pressure scaling。
P0/DG density denominator、非冻结 pressure/strain 依赖及不兼容 boundary/backend 继续拒绝。
reference-density profile 参数不是 body-density controls；没有实现其通用参数映射。

本批完成 finite-dimensional material capability 和 framework ROL 接线，不等于任意生产材料参数、
高维 FE inversion 或 distributed shell 已完成。后续主要工作是实际材料 provider 的 sampler 与
pullback、控制尺度/metric/regularization、CI 入口及分布式 backend。既有 partial representative
修正保持原含义；generalized representative/Krylov reverse、curved forward 修复、nonlinear/time
adjoint 和 self-gravitating geoid 继续作为独立延后任务。
