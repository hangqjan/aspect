# 第四批正式化：bounded serial transpose backend — 2026-12-04

## 实现与架构边界

`StokesAdjointSolver::solve_serial_conservative_transpose(seed,mean,adjoint)` 将冻结原型的
LAPACK dense transpose 搬入现有 solver 类。没有创建平行 solver manager，没有将此方法
接到默认 `solve()`，也没有修改已有 `solve_conservative_transpose()` distributed backend。
正式参数/workflow/backend selection 留待后续批次。

- `include/aspect/adjoint/operators/stokes_adjoint_solver.h`：新增显式调用方法与
  `SerialStokesTransposeDiagnostics`，写明 input coordinates、admission、memory bound 与
  diagnostics 的含义。
- `source/adjoint/operators/stokes_adjoint_solver.cc`：原型 free-space extraction、bordered
  LU、transpose null-pairing solve、真实残差复算及 full-vector export。保留原算术遍历顺序。
- `instantaneous_prototype/prototype.cc`：删除局部 `transpose()`，调用正式方法；仍负责
  normalization transpose / homogeneous constraint zeroing / pressure scaling，以及
  选择与 forward representative 对应的 mean。
- 本目录测试插件仅验证 API 与资源上限，不是生产 backend 的替代实现。

## 实际求解方程

输入 `seed` 已由 caller 变换为 assembled algebraic coordinates，令 `E` 为 free-space
embedding，`K_f=E^T K E`，`F_f=E^T F`，`n_f` 是 pressure part 的常数 1 向量，
`n_pressure` 为 pressure DoF 数。当前压力不含 constrained DoF，因此：

```
B = [ K_f^T                  F_f ]
    [ n_f^T/sqrt(n_pressure)    0 ]

B [psi_f; alpha] = [E^T seed; 0]
```

方法返回 `E psi_f`，其他 fields 为零。Mean `F` 可以来自 native normalization，也可以是
原型实际采用的 normalized weighted pressure-mass mean；它是显式输入，不由 backend
静默选择。主验证仍用 `PROTOTYPE_REPRESENTATIVE='weighted mass'`。

这是一项显式 bordered solve。Raw equation `K_f^T psi_f=E^T seed` 不一定成立：

```
raw_residual = K_f^T psi_f - E^T seed
             = augmented_top_residual - F_f*alpha
```

Raw residual 与 augmented residual 分别保留，不能只报告 augmented residual 代替原方程
误差。后者沿用 `1e-9*(1+||E^T seed||)` 的独立 true-residual 验收，不是修改 forward
Stokes 的 `1e-12` 或 sensitivity 中的 `1e-10` 容差。

原始 `rhs_compatibility` 字段是 `(B^{-T} e_last)^T [E^T seed;0]` 的 pairing。它的归一化
由 border 决定，不是一般的 Euclidean-normalized nullspace compatibility certificate，
也不证明实际左右零空间维数。当前 backend 是 direct LU，没有 Krylov estimated residual；
原型 JSON 中 `primal_estimated` 是 forward solver 的估计残差，不能混作 LU 估计值。

## Admission、生命周期与内存

- 仅 serial native 3D spherical shell、conservative continuity、Q2 velocity / Q1 pressure。
- 已有 assembled two-block Picard matrix，拒绝 matrix-free/direct-primal/melt/Newton 路径；
  caller 负责 assembled snapshot 对应当前已接受 forward state，材料依赖仍按冻结模型处理。
- Homogeneous Dirichlet constraints，无 pressure constraints；不接受 hanging/periodic/free-slip
  component couplings 或非齐次 essential constraints。
- 输入为有限的 owned full-system vectors：seed 仅含 Stokes entries，constrained entries
  已置零；mean 只含 pressure entries 且其常数 pairing 为 1。
- 在任何 dense matrix 分配之前检查 `free.size()<=3500`，再转为 unsigned matrix size，
  避免先转换后溢出；没有 MPI fallback，也不自动扩大此上限。
- LU 和 residual certificate 完成后才向 caller output 写入；非法输入/size rejection 不
  修改 output。正式方法不写 simulator matrix/RHS/state，不构造额外 forward 离散。

## 仍未迁移的 control/representative 部分

`ConservativeCBFControls` 已经是正式的 P0 eta/log-eta 与 continuous Q1 density sampler / VJP。
本批不改变它的行为。Benchmark 的 weighted representative viscosity correction 仍是沿
`eta_basis` 收缩的两个 scalar（additive/log eta），不是完整 P0 coordinate covector。

这使冻结的方向梯度/两参数 density inversion 可继续复现，但不足以宣称一般高维
viscosity optimization 已集成。后续需要将已有修正的 sampling/typed control accumulation
与现有 control API 对齐；不以本次迁移为理由开展 generalized Krylov representative
pullback、右零模结构修复或新的压力 assembler。

## 验证入口

| 实际验收 | 结果 |
|---|---|
| 六类 fixed-state VJP / FD / mutation gaps | 全部通过，与第一批逐位相同 |
| 18 组 reduced Taylor | 全部通过；gradient / FD / orders / raw 与 augmented residual 相对冻结版差值全为 0 |
| Backend pairing / multiplier、forward pre/post true 与 estimated residual | 18 组与第三批逐位相同 |
| Pressure scale / initial-pressure / solver-tolerance sensitivity | 10 个对照与第一批逐位相同，保留原始非零敏感性 |
| 非零 density point | 两个方向通过，与第一批逐位相同 |
| Density synthetic inversion | 9 次接受迭代，11 次 evaluations，所有参数/loss/gradient 与冻结版逐位相同 |
| API / resource guard | 两个真实 forward fixtures 通过，5 类非法输入与 size rejection 均保留 caller output |
| 原相关 unit regressions | 16 cases / 1009 assertions 通过，原测试未修改 |
| 冻结学习包 | 294 source snapshots、44 framework files 与 tag 校验通过 |

完整原型 153 次真实 ASPECT 运行约 294.0 秒，运行树峰值 251.4 MiB；最终 API audit
约 6.4 秒，峰值 247.6 MiB。RSS sum 会重复共享页；本批不声称此前客户端 80G 内存问题
的根因已经修复。仅执行 Release，未重新执行 Debug、Cartesian MPI 或 distributed shell
验收；原 distributed 实现及 Cartesian callers 均未修改。

主程序使用 Release、4 个编译进程；两个插件均从同一 build tree 重建。
完整原型仍执行原始 `run.py --suite all`，保留六类 fixed-state、18 组 reduced Taylor、
pressure/tolerance sensitivity、非零 density point 与 synthetic inversion。

```sh
cmake --build build-adjoint-release -j 4
cmake -S benchmarks/adjoint_compressible_stokes/instantaneous_prototype \
  -B /tmp/aspect-integration-p4/prototype-release \
  -DAspect_DIR="$PWD/build-adjoint-release" -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/aspect-integration-p4/prototype-release -j 4
PROTOTYPE_REPRESENTATIVE='weighted mass' python3 \
  benchmarks/adjoint_compressible_stokes/instantaneous_prototype/run.py \
  --aspect "$PWD/build-adjoint-release/aspect" \
  --plugin /tmp/aspect-integration-p4/prototype-release/libinstantaneous_compressible_prototype.release.so \
  --output /tmp/aspect-integration-p4/e2e --suite all
```

API audit：将本目录配置并编译为 `/tmp/aspect-integration-p4/audit-release` 后：

```sh
python3 benchmarks/adjoint_compressible_stokes/production_integration/backend/run_checks.py \
  --aspect "$PWD/build-adjoint-release/aspect" \
  --material-plugin /tmp/aspect-integration-p4/prototype-release/libinstantaneous_compressible_prototype.release.so \
  --audit-plugin /tmp/aspect-integration-p4/audit-release/libserial_transpose_integration.release.so \
  --output /tmp/backend-checks-new
```

测试在 1896-free-DoF coarse shell 验证 zero seed、5 类非法输入，以及 state/RHS/matrix action
不变；在 17140-free-DoF refined shell 验证 pre-allocation size rejection 与 output 不变。
第一轮 size test 曾因 deal.II exception 文本自动换行而误判，v2 只修正 whitespace matching
并明确记录实际 free DoF 数。失败日志保留，没有放宽 backend 或数值验收标准。

所有原始输入/环境/输出、memory guard traces、summaries、冻结比较和 SHA256 均保留在
`validation_2026-12-04/`。学习包/tag、native forward、production 默认及原回归测试不变。
本批不删除无关运行数据，也不宣称完整 workflow 或 distributed shell 已通过验收。

压缩 archive 包含 1194 个记录，涵盖成功和失败 fixture；不提交 binaries 或重复全默认
参数 dumps。记录器强制核验冻结比较、最终 guard exit status 和 archive 逐文件 SHA256：

```sh
python3 benchmarks/adjoint_compressible_stokes/production_integration/backend/record_validation.py \
  --runtime /tmp/aspect-integration-p4 --output /tmp/backend-evidence-new
```
