# 第六批正式化：accepted-state capture 与 prepared reverse stage — 2026-12-04

## 实现落点

本批沿用现有 `adjoint/core/simulator_state` 和 `InstantaneousStokesWorkflow`，移除
benchmark material 中的 static solver-state pointers / ad-hoc `post_stokes_solver` observer。
没有另建 manager，没有修改 `InstantaneousStokesWorkflow::run()` 的 admission 或默认行为。

- `simulator_state.h/.cc` 新增 `InstantaneousStokesStateCapture<dim>`。对象拥有两个 owned
  full-system vectors（initial-denormalized / accepted pre-normalization），不保存 trajectory。
  `arm()` 明确开始一次观察；首个 accepted signal 消费 arm，后续 signals 不覆盖已有 frame。
  failed signal 使 frame 不 ready；重新 arm/disarm 会使旧 frame 不可读。
- Signal connection 由 `boost::signals2::scoped_connection` 管理，capture 不可 copy/move，
  destructor 在 vector 释放前断开 slot。没有 process-global snapshot 指针。
- `instantaneous_stokes_workflow.h/.cc` 新增 typed `PreparedConservativeAdjointResult` 与
  static `evaluate_prepared_conservative_state()`。这是既有 workflow 的显式 stage，不需要
  dummy Objective manager，也不自行创建或选择 objective。
- `instantaneous_prototype/prototype.cc` 只保留 synthetic material/control setup、objective
  value/physical seeds/direct paths、方向收缩与报告输出；反向编排改调上述正式 stage。

原有 `ScopedSimulatorState` 行为不变；新增检查使用它恢复刻意修改的 state。原 `run()` 中
两个原有源码评论保留，不在本批中修改 Cartesian 或 incompressible workflow。

## Native signal 的实际位置与 capture 合同

`source/simulator/solver.cc` 的 iterative primal path 按以下顺序执行：

```
solve -> distribute constraints -> rescale pressure to physical units
      -> install accepted solution_vector -> post_stokes_solver
      -> native pressure normalization
```

Capture 只适用于 `solution_vector` 就是 `SimulatorAccess::get_solution()` 的这条 native
primal path，不能自动用于 `solve_stokes(other_vector)`。Caller 必须在该 solve 前 arm，
并提供实际 initial-denormalized vector；类不猜测初始 pressure profile 或 offset。
Benchmark 的零 adiabatic-pressure 假设与额外 initial-pressure shift 仍只留在 fixture。

初始化 hook 比首个 timestep/nonlinear-iteration counters 更早。因此 epoch metadata 在
**accepted signal** 到达时绑定，而不是把 `post_set_initial_state` 的 sentinel counters 当作
accepted epoch。Pressure scaling / solver estimate / requested tolerance 一并捕获。

Getters 拒绝 missing/failed/disarmed frame，检查当前 DoF ownership、time、step、iteration
和 normalization configuration。Caller 必须在 mesh/mapping/state 改变后重新 arm；本类
不能自动识别所有 same-size remeshing 或 material/cache reassembly，也不宣称具备通用
solver-representative tracking。Observer 不写 native solution、RHS 或 normalization offset。

## Prepared stage 的实际图

输入为同一 simulator 的 accepted capture、**physical state seed** 和 typed direct material
paths。Stage 顺序是：

1. 检查 capture epoch/owner 和 pressure scaling。
2. 用未改动的 native normalization 重放 pre-normalization state，确认其与当前 state 相符。
   这是 state identity 检查，阈值为 `128*epsilon*(1+||state||)`；不是 forward residual 修正。
3. 调用正式 `PressureNormalization::vjp`，随后 homogeneous constraint transpose 与 pressure
   scaling 各做一次。
4. 在同一局部 context 中构造 native mean 或实际 weighted pressure-mass mean，调用显式
   bounded serial transpose backend；保留 raw/augmented residual、pairing 和 multiplier。
5. 调用 `ConservativeCBFControls::evaluate`，按显式选项加第五批已有 partial representative
   viscosity covectors，保留 representative defect。
6. 复算 normalization 前/后的实际 forward residual，并返回拥有数据的 typed result。

Stage 不 assemble/solve forward，不执行 native postprocessors，不评价 loss，不做 RHS
projection，不改变 pressure coupling。Caller 负责 native caches 与同一 accepted material /
mesh snapshot 一致。返回的 P0/CG1 vectors 是 coordinate covectors，Q1 density 不伪装成
cell-only `KernelRepository` 项。结果的控制空间编号随 mesh/DoF 变化失效。

本 stage 沿用已验证 serial 3D shell、frozen material dependencies、fixed mesh/pressure gauge
范围及 bounded backend 的 admission。它保留 prototype 的诊断/验收行为，没有放宽旧
`run()` 的 conservative Cartesian primal certificate，也没有静默打开 spherical admission。

## 测试分工

`run_checks.py` 执行两个独立 fixture：

- lifecycle fixture 在真实 native forward 之后，**明确注入测试用 signal metadata**，验证
  failure invalidation、one-shot、重新 arm/disarm、非法 layout 拒绝与三轮 RAII slot cleanup。
  它只验证 observer 机制，不把注入的 signal 当作 pre-normalization forward reference。
- native fixture 使用真实 native signal capture，检查 exactly one accepted snapshot、native
  normalization replay、zero-seed prepared solve/control outputs、invalid seed 与改动 state 的
  拒绝。刻意 state 修改由原 `ScopedSimulatorState` 恢复，独立核对 state/RHS/matrix action。

最初 native fixture 曾因在 arm/initialization 绑定 counters 而被 stale 检查拒绝；改为
accepted signal 绑定后重跑成功。该失败日志保留。测试夹具编译也曾误用不存在的
`get_system_rhs()`，已改用正式 `assembled_linearization().right_hand_side`；没有因此新增
Simulator accessor 或改动 forward。

完整原 18 组 reduced Taylor、六类 fixed-state、sensitivity、nonzero density 和 inversion
重新执行。第五批 24 组 multi-coordinate reduced checks 也经新 stage 重跑。所有比较针对
第五批已验证的数据；第五批相对 frozen v1 的舍入差异原样保留，不回写 frozen 数据。

## 复现

| 实际验收 | 结果 |
|---|---|
| 原六类 fixed-state VJP / FD / mutation gaps | 全部通过，与冻结结果逐位相同 |
| 原 18 组 reduced Taylor | 全部通过，完整 rows（含 samples、gradient、FD、orders 和 diagnostics）与第五批逐位相同 |
| 第五批 24 组多方向 reduced checks | 全部通过，完整 summaries 与第五批逐位相同 |
| Sensitivity / 非零 density point | 与第五批逐位相同 |
| Density synthetic inversion | 9 次接受迭代，11 次 evaluations，所有参数/loss/gradient 与冻结版逐位相同 |
| Native capture frames | 291/291 各捕获一次，normalization replay error 全为 0 |
| Capture API | 三轮生命周期、12 个拒绝检查、slot count 恢复、failure/one-shot 通过 |
| Native prepared stage | Zero seed、2 类拒绝检查、state/RHS/matrix action 不变通过 |
| 原相关 unit regressions | 16 cases / 1009 assertions 通过，原测试未修改 |
| 冻结学习包 | 294 source snapshots、44 framework files 与 tag 校验通过 |

完整原型 153 次真实 ASPECT 运行约 298.9 秒，运行树峰值 251.9 MiB；多方向 144 次
运行约 275.7 秒，峰值 210.0 MiB。两个 drivers 并行执行，时间不可相加为 wall clock。
RSS sum 会重复共享页；本批不声称此前客户端 80G 内存问题的根因已经修复。仅执行 Release，
未重新验收 Debug 或 distributed shell；此前 Cartesian run admission/实现未修改。

主程序与两个插件均使用匹配的 Release build，主程序用 4 个编译进程。全套 prototype：

```sh
PROTOTYPE_REPRESENTATIVE='weighted mass' python3 \
  benchmarks/adjoint_compressible_stokes/instantaneous_prototype/run.py \
  --aspect "$PWD/build-adjoint-release/aspect" \
  --plugin /tmp/aspect-integration-p6/prototype-release/libinstantaneous_compressible_prototype.release.so \
  --output /tmp/aspect-integration-p6/e2e --suite all
```

将本目录配置并编译为 `/tmp/aspect-integration-p6/audit-release` 后，API checks：

```sh
python3 benchmarks/adjoint_compressible_stokes/production_integration/workflow/run_checks.py \
  --aspect "$PWD/build-adjoint-release/aspect" \
  --material-plugin /tmp/aspect-integration-p6/prototype-release/libinstantaneous_compressible_prototype.release.so \
  --audit-plugin /tmp/aspect-integration-p6/audit-release/libprepared_workflow_integration.release.so \
  --output /tmp/capture-checks-new
```

多坐标检查复用 `representative/run_checks.py --suite reduced`。实际 inputs/environment、
commands、成功与早期失败日志、memory traces、summaries、冻结比较和 SHA256 均保留在
`validation_2026-12-04/`，不提交 binaries 或重复全默认参数 dumps。

Archive 包含 2940 个记录，包括早期 epoch 失败与最终成功 fixture。重新收集/比较使用：

```sh
python3 benchmarks/adjoint_compressible_stokes/production_integration/workflow/record_validation.py \
  --runtime /tmp/aspect-integration-p6 --output /tmp/workflow-evidence-new
```

## 下一步的明确接口工作

现有 `ConservativeCBFMisfit::assemble_adjoint_right_hand_side()` 已处理 E^T / pressure scaling，
旧 geoid objective 也有自己的 boundary/kernel contract。新 stage 接收 physical seed，
**不能把现有 algebraic RHS 直接再送入 N^T/E^T/scaling**。

后续应在现有 `Objective::InstantaneousInterface` / manager 中明确 physical-seed + typed
material paths capability，再接入现有 `run()`，不另建 manager；保留 Cartesian 现有接口。
同时需要由 workflow 在真实 primal 调用前建立 initial-denormalized context，并显式配置
受限 serial backend。不能将 fixture 的 `surface_pressure` 去除规则泛化到任意初始场。

这些 objective capability、参数 admission、facade/repository 与 optimizer 接线仍未完成。
本批不开展新的 forward discretization、curved CBF 重设计、一般化 representative pullback、
非线性、时间依赖或 self-gravity。冻结 tag、学习包和历史报告不修改。
