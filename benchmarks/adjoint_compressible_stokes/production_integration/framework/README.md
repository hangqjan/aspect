# 第七批：参数驱动的 native compressible adjoint framework

验收日期：2026-12-04。父提交 `f59ca9a2a`，分支 `adjoint-compressibility-integration`。
本批将前六批已迁入 framework 的算子接入实际参数、Objective Manager、instantaneous workflow
和内置梯度输出。没有新增 forward discretization，没有改变默认 backend，也没有修改冻结学习包。
当前版本是有明确支持范围的 framework 集成里程碑，不代表任意材料、网格和求解器均已支持。

## 使用入口与实现架构

完整可运行示例为 [native_geoid.prm](native_geoid.prm)。其合成材料由本目录的 fixture library
提供；loss、CBF/geoid VJP、normalization、transpose solve 和控制空间回传均由正式 framework 执行。
示例选择内置 `adjoint kernels` 输出，不依赖 fixture 的结果 reporter。

```text
Adjoint 参数 → Manager → InstantaneousStokesWorkflow::run_native
  → 原生 assemble_and_solve_stokes + accepted-state RAII capture
  → 原生 forward postprocessors → Objective::Manager
  → CBF/GeoidObjective 的 NativeConservativeInterface
  → physical state seed + typed direct material paths
  → native Nᵀ → 约束 Eᵀ → pressure scaling
  → StokesAdjointSolver::solve_serial_conservative_transpose
  → ConservativeCBFControls + 已验收 partial representative viscosity correction
  → 每 objective 的 PreparedConservativeAdjointResult
  → Manager façade → 内置 adjoint kernels CSV / 外部 benchmark optimizer
```

主要源码（仓库根目录为相对路径基准）：

| 文件/类 | 本批职责 |
|---|---|
| `include/aspect/adjoint/objective/objective_functional.h` 与对应 `.cc` | 新增可选 physical-seed capability、typed seed/evaluation；沿用现有 objective registry 和 manager |
| `conservative_cbf_misfit.h/.cc` | native physical state seed 和 direct paths；先不做 pressure-sum assertion、Nᵀ、约束或 scaling，防止重复处理 |
| `geoid_objective.h/.cc` | 调用正式 ConventionalGeoidOperator，组合 volume、surface、CMB 路径；复用参数化 observations 和 coefficient weights |
| `instantaneous_stokes_workflow.h/.cc` | 参数声明、支持范围检查、实际初始场捕获、forward/physical-seed/reverse 编排、typed 结果 |
| `manager.h/.cc`、`manager_cbf.cc` | 沿用既有 façade；按 objective 暴露结果和 Q1 control space；拒绝错误 optimizer 组合 |
| `source/postprocess/adjoint_kernels.cc` | 内置 Q1 density/P0 viscosity 双空间输出及 residual diagnostics；保留旧输出路径 |

前六批中的 `PressureNormalization`、`ConservativeCBF`、`ConventionalGeoidOperator`、
`StokesAdjointSolver`、`ConservativeCBFControls`、`InstantaneousStokesStateCapture`
继续分别拥有各自数学职责。本批没有在插件中重建这些算子，也没有另建一套 adjoint manager。

Native CBF 的完整链仍为实际 raw assembly → shared-node writer map → boundary mass inverse →
normal contraction → pressure mean subtraction → density contrast division。其 VJP 包含
velocity/pressure、compressible strain correction、direct viscosity、volume density、boundary
sampling/denominator 和实际写入规则的 transpose。固定压力规范下对原生算子求导；不宣称原生曲面
CBF 自身 gauge invariant。最后由 workflow 对真实 forward normalization 单独施加 Nᵀ。

初始状态直接取 `Simulator::current_linearization_point`，再应用实际 native
`last_pressure_normalization_adjustment` 的反操作，与 `solve_stokes()` 的起始代表一致。
不再假设初始 adiabatic pressure 为零。capture 仍只接受一次成功 primal snapshot；重放 N 与实际
解比较。每个 objective 的物理 seed 在 Nᵀ/约束/scaling 后才变成 algebraic adjoint RHS。

## 参数和输出的含义

```text
subsection Adjoint
  set List of objectives = geoid
  subsection Instantaneous Stokes
    set Backend = serial native conservative
    set Frozen material state dependencies = true
    set Pressure scaling = 2.3
  end
end
```

`Backend = existing`、frozen acknowledgment 为 false、pressure scaling 为 1 是默认值。
新 backend 必须主动选择并确认 frozen scope；其固定 pressure scaling 参数不改变旧 backend。
`Adjoint/Geoid/Coefficient residual scale` 默认 1，旧运算路径保持不变；若显式取 σ，则
`J = 1/2 Σ w[(C−Cobs)²+(S−Sobs)²]/σ²`，seed 同样除以 σ²。它是固定 residual 单位/权重，
与 Stokes pressure scaling 是两个独立参数。benchmark 使用 σ=G，复现冻结版的无量纲 loss。

可以同时选择 `geoid, conservative CBF misfit`；每项有独立 adjoint、direct paths、结果和文件。
内置 `adjoint kernels` 输出：

- `adjoint_native_000_geoid_q1_density_rank_00000.csv`：全局 Q1 control DoF、坐标、coordinate dual、L2 Riesz；
- `..._p0_viscosity_rank_00000.csv`：cell ID、体积、additive/log coordinate dual 及对应 L2 Riesz；
- `..._diagnostics.txt`：loss、estimated/requested primal residual、normalization 前后真实残差、raw/augmented transpose residual、border pairing、gauge multiplier、representative defect、capture/replay。

坐标对偶与 Riesz 表示不能混用：方向导数用 dual 与控制系数方向配对；P0 Riesz 是 dual 除以
cell volume，Q1 Riesz 通过控制质量算子获得。Q1 density 不会被塞入旧 cell-only KernelRepository。
Manager 的 typed accessor 可供后续 material optimizer 使用；旧 initial-temperature optimizer
在该 backend 下明确拒绝，尚未新增通用 material optimizer。

## 验收结果

[验证 metadata](validation_2026-12-04/metadata.json) 记录源码 SHA、编译/运行 guards 和原始归档 SHA。
[taylor-summary](validation_2026-12-04/taylor-summary.json) 保留全部 18 组数据，包含每步扰动、FD、
adjoint、Taylor order 和 primal/transpose diagnostics；其余表见同目录。
[gradient_table.csv](validation_2026-12-04/gradient_table.csv) 提供 18 组 residual、FD、adjoint、relative error、
最小 Taylor order 的单表；[inversion_table.csv](validation_2026-12-04/inversion_table.csv) 提供
11 次 evaluation 的参数、loss、gradient 和 gradient norm。evaluation 包括 line-search trials，不冒充 accepted iterations。

| 检查 | 结果 |
|---|---|
| 参数驱动的真实 ASPECT 执行 | 170 次，全部 accepted capture=1、normalization replay error=0 |
| surface/CMB/mixed topography 与 surface/CMB/full geoid × viscosity/density/mixed | 18/18；原阈值不变，最小 Taylor order 1.8797345103，最大 FD error 2.1251e−11 |
| 对第六批 value/gradient 对照 | 最大 value 差 2.0817e−17，最大 gradient 差 2.7756e−17；逐项浮点比较界见 baseline_comparison.json |
| 初始压力、scaling、tolerance sensitivity | 保留原 10 项 sensitivity；另加非零 adiabatic pressure 的 density/viscosity FD |
| volume-only、mixed topo FD 与多 objective | 全部通过；多 objective 各项与单独执行 bitwise 相同 |
| 球壳两参数 density inversion | 9 次 accepted iterations、11 evaluations；11 条参数/loss/gradient 均与冻结版 bitwise 相同 |
| recovered / 最终 loss | (0.12000000000951766, −0.07999999997246035) / 1.3390e−23，初始 (0,0)，目标 (0.12,−0.08) |
| 非法配置 | 12/12 明确拒绝，包括 MPI2、过大网格、P0 denominator、state-dependent EOS、BFBT、缺少 frozen acknowledgment |
| 内置输出独立核查 | CBF 单项及 geoid+CBF；每项 150 个 Q1 DoFs、96 个 P0 cells，CSV dual 方向收缩与独立 reporter 一致 |
| 旧 Cartesian velocity/CBF | 各 7 cases、3 derivative checks；另有原 velocity MPI2 residual/Riesz/repository 检查通过 |
| Release 单元检查 | 16 test cases / 1009 assertions，通过 |
| 冻结学习包 | 294 snapshots、44 framework files、4594 index entries 验证通过 |

原始误差阈值 `|gFD−gAdj| < 1e−9 + 1e−5 |gAdj|`、Taylor order >1.8 均未放宽。
参数解析和 loss 分组会造成极小浮点差异，不宣称所有 18 组的所有数字 bitwise 相同。
反演每次 evaluation 的参数、loss、gradient 见 inversion-history.json，accepted iteration 摘要见
inversion-summary.json。raw/augmented transpose residual 与 primal pre/post-normalization residual
分别记录；其中较大 post-normalization residual 不被 projection 或 residual correction 隐藏。

运行平台为 macOS AppleClang 21、deal.II 9.6.0、Trilinos 16.2.0、p4est 2.8.7，Release build；
本批未宣称重新完成 Debug 全套验证。全套 170 次测试约 333 秒，test-tree 峰值 RSS 约 251 MiB；
这些数值只描述该测试进程树，不等同于 Codex/ChatGPT 客户端内存泄漏结论。

## 复现

以下命令从仓库根执行；路径可替换，构建 fixture 时必须使用同一次 ASPECT build，防止 ABI 混用。
需要现有 ASPECT/deal.II 安装、Python NumPy/SciPy。先按现有项目配置建立 Release build。

```sh
cmake --build build-adjoint-release -j6
cmake -S benchmarks/adjoint_compressible_stokes/production_integration/framework -B /tmp/aspect-integration-p7/fixture-release -DAspect_DIR="$PWD/build-adjoint-release" -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/aspect-integration-p7/fixture-release -j6
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 benchmarks/adjoint_compressible_stokes/production_integration/framework/run.py --aspect "$PWD/build-adjoint-release/aspect" --plugin /tmp/aspect-integration-p7/fixture-release/libnative_framework_fixture.release.so --output /tmp/aspect-framework-reproduce --suite all
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 build-adjoint-release/aspect benchmarks/adjoint_compressible_stokes/production_integration/framework/native_geoid.prm
```

示例 PRM 中 `.so` 路径需对应实际构建位置。最后一条运行内置 exporter。
`run_rejections.py --help` 和 `check_exports.py --help` 给出负例/CSV 测试参数；完整真实命令、
每 case PRM 和环境、构建日志、失败后修正的试验都保留在 experiments.tar.gz 中，文本成员进一步
以 gzip 压缩。metadata.files_sha256 是每个 tar member 的 SHA256，raw_archive_sha256 验证整个包。
`record_validation.py` 用断言复核摘要、历史和 guards 后重新生成证据，不执行新的 PDE 求解。
运行 `python3 benchmarks/adjoint_compressible_stokes/production_integration/framework/verify_validation.py`
可独立检查归档、摘要和当前 source SHA，不解压、不求解 PDE。

## 支持范围、仍属 fixture 的内容与延后事项

支持 serial MPI1、3D 原生球壳、fixed mesh、closed no-slip top/bottom、Q2/Q1、≤3500 free DoFs、
独立 Function reference-density profile、material averaging=none、frozen coefficients 和固定 pressure
scaling。材料必须正确声明 compressible capability 和 pressure/strain-independent viscosity/density。
普通 incompressible Simple material 不能直接配合本压缩质量方程，不能为使示例运行而绕开原检查。
连续 Q1 body-density field 必须给 boundary denominator 唯一 trace；P0/DG density+denominator 拒绝。
P0 viscosity 保留。reference-density profile 本身的参数不属于本组反演控制。

`fixture.cc` 保留合成材料、连续密度方向、P0 黏度方向、truth export 和 independent reporter；
不包含 adjoint solve、normalization VJP、CBF/geoid derivative 或 objective loss 实现。
`run.py` 保留独立 SciPy loop 和 frozen acceptance driver，实际每次 evaluation 都走参数驱动 framework。
`quiet.cc` 只在负例进程禁用异常 stack symbolization，防止错误输入使 atos 占用过多内存；不修改生产诊断策略。

本阶段没有提供任意 material-model 参数到 typed physical covector 的自动 pullback、通用 optimizer
或 distributed shell backend。跨分区结果尚未获得 v1 保证。partial weighted-representative viscosity
修正保持已验收含义，不宣称 general solver representative/Krylov differentiation。
曲面右零模结构修复、generalized representative pullback、projected implicit compressibility、
新曲面 CBF discretization、nonlinear rheology、time dependence 与 self-gravitating geoid 继续延后。

保留失败证据：第一次扩展 FD 使用单个较粗中心差分，额外 mixed/非零初压检查受截断误差影响；
最终改为原 acceptance driver 同样的 half-step Richardson，再完整重跑 170 次。负例早期 expected
messages 与更早触发的 existing forward guard 不一致，修正为实际消息后 12 项全过。
一个不兼容 Simple-material 临时输入被 forward 正确拒绝，其异常 symbolization 触发测试树内存上限；
随后用兼容材料和内置 exporter 完成有效示例，没有放宽 forward admission。

没有删除唯一历史结果、原验收测试、冻结 tag 或学习包。日常入口集中到本目录；旧 adapters
仍为独立数值 reference，暂不因本批已集成就删除其原始证据。
