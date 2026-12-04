# 第三批正式化：conventional geoid composition — 2026-12-04

## 沿用现有模块

`ConventionalGeoidOperator<dim>` 放在 `adjoint/operators`，组合已有 native harmonic
helpers、`DensityGeoidOperator` 与 typed `CBFMaterialCovectors`。它不是新的 forward
离散、objective manager 或 solver。原 `GeoidObjective` 的旧实现、参数和 workflow
admission 均保持不变；本批完成可复用算子迁移，完整 workflow 接线仍在后续批次。

- `include/aspect/adjoint/operators/conventional_geoid_operator.h`：配置、snapshot API 与 typed covectors。
- `source/adjoint/operators/conventional_geoid_operator.cc`：coefficients 合成、nodal topography
  transpose 与 volume/boundary-average density sample covectors。
- `instantaneous_prototype/prototype.cc`：删除组合积分与反传实现，调用正式算子；保留合成
  target 文件、coefficient-space loss、输出、mutation 分发、CBF 组合和优化 orchestration。
- `DensityGeoidOperator`、harmonic helpers、`ConservativeCBF` 与 control-space pullback
  复用原实现，没有把 P0 cell-average kernel 当成 CG1 gradient。

## 方程与返回值

对固定半径、重力、mesh/mapping、harmonic range 和材料状态依赖：

```
N = A_rho(rho) + I_surface A_surface(h_surface, Delta_surface)
                  + I_cmb A_cmb(h_cmb, Delta_cmb)
Delta_surface = mean_top(rho) - rho_above
Delta_cmb     = rho_below - mean_bottom(rho)
```

`coefficients()` 返回构造时的 native forward coefficient snapshot。调用者从 objective
构造 replicated coefficient seed `q=dJ/dN`，`vjp(q)` 返回：

1. `topography[0/1]`：surface/CMB 的 owned temperature-carrier nodal dual，使用 native
   harmonic projection 的 `QGauss(temperature_degree)`；禁用的 branch 为零。
2. `material`：volume-density quadrature covectors，以及边界平均密度的 face-quadrature
   covectors；二者均含 JxW，不再乘一次。Boundary average 使用 native
   `introspection.face_quadratures.temperature`，不与 CBF support-node denominator 混用。
3. `density_contrast[0/1]`：对应 `q dot N_boundary / Delta_boundary`，与 volume-density
   和 nodal denominator 的导数含义分开。

调用者将每个 nodal dual 送入正式 `ConservativeCBF`，再将所有 direct material covectors
送入现有 control-space sampler/pullback，最后合并物理 state dual。Pressure normalization
transpose、constraints、pressure scaling 与 transpose solve 仍由上层分别执行一次。

构造时只计算启用的 boundary branches，volume-only 不读取 CBF 或 BoundaryDensities cache。
Surface/CMB 系数按冻结版的 surface-then-CMB 顺序相加。Class 不读取 benchmark environment
变量，也不包含 truth、loss 权重、G 缩放或 SciPy 优化逻辑。

## 范围和限制

- Native 3D spherical shell，fixed material dependencies / geometry / gravity；非 self-gravitating。
- Snapshot 构造前 native caches 必须对应当前 state。state、material、mesh、mapping、配置
  变化后重建；sample covectors 的 cell iterators 限当前 mesh 生命周期。
- Harmonic range、正有限 radii/gravity、finite exterior densities 和 seed layout 显式校验；
  启用的边界要求有限非零 density contrast。安全的非零局部分母由 CBF 算子另行检查。
- Exterior density configuration 是 harmonic scaling 的物理参数；CBF denominator 的外部
  密度仍由 native CBF 配置决定。Caller 负责按同一物理模型配套；当前 benchmark 两者一致。
- 不自动启用 distributed shell workflow，不宣称 native CBF 跨分区不变，也不处理新的
  curved discretization、representative pullback、time-dependent/nonlinear/self-gravity。
- 现有 production `GeoidObjective` 仍使用旧 boundary operator/kernel 接线；后续需通过
  workflow/control/backend 迁移才能选择这套已验证的 compressible composition。

## 复现入口

| 实际验收 | 结果 |
|---|---|
| 六类 fixed-state VJP / FD / mutation gaps | 全部通过，与第一批逐位相同 |
| 18 组 reduced Taylor | 全部通过；gradient / FD / orders / raw 与 augmented residual 相对冻结版差值全为 0 |
| Pressure scale / initial-pressure / solver-tolerance 对照 | 10 个对照与第一批逐位相同；保留原始敏感性，不宣称代表解影响恒为零 |
| 非零 density control 点 | 两个方向通过，与第一批逐位相同 |
| Density synthetic inversion | 9 次接受迭代，11 次 evaluations，所有参数/loss/gradient 与冻结版逐位相同 |
| Volume-only | Density / mixed Taylor 通过，eta gradient 与目标变化均为 0 |
| 原相关 unit regressions | 16 cases / 1009 assertions 通过，原测试未修改 |
| 冻结学习包 | 294 source snapshots、44 framework files 与 tag 校验通过 |

完整原型 153 次真实 ASPECT 运行约 292.2 秒，运行树峰值 252.6 MiB；新增 volume-only
10 次运行约 19.4 秒，峰值 209.0 MiB。4 个编译进程重建约 230.6 秒，峰值约 3095.6 MiB。
RSS sum 会重复共享页；本批不声称此前客户端 80G 内存问题的根因已经修复。
本批是 Release 验收，未执行 Debug 或分布式球壳验收。CBF/Cartesian caller 源码未修改，
上一批 81 个 Cartesian 审计仍保留，本批没有重复执行这些算例。

主程序和插件必须使用匹配的 Release build。`instantaneous_prototype/run.py --suite all`
保留原 18 组 reduced Taylor、六类 fixed-state、sensitivity、nonzero density 和 inversion。
显式设置 `PROTOTYPE_REPRESENTATIVE='weighted mass'`，与冻结验收一致。

```sh
cmake --build build-adjoint-release -j 4
cmake -S benchmarks/adjoint_compressible_stokes/instantaneous_prototype \
  -B /tmp/aspect-integration-p3/prototype-release \
  -DAspect_DIR="$PWD/build-adjoint-release" -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/aspect-integration-p3/prototype-release -j 4
PROTOTYPE_REPRESENTATIVE='weighted mass' python3 \
  benchmarks/adjoint_compressible_stokes/instantaneous_prototype/run.py \
  --aspect "$PWD/build-adjoint-release/aspect" \
  --plugin /tmp/aspect-integration-p3/prototype-release/libinstantaneous_compressible_prototype.release.so \
  --output /tmp/aspect-integration-p3/e2e --suite all
```

`run_volume_checks.py` 使用相同真实 forward postprocessor reference 和复用的 benchmark
材料 adapter，单独关闭两个 boundary contributions，验证 density/mixed Taylor 与 eta
不影响 volume-only objective；它不把 volume-only 强行塞进要求非零 CBF mutation gaps 的
旧 fixed-state driver。

```sh
PROTOTYPE_REPRESENTATIVE='weighted mass' python3 \
  benchmarks/adjoint_compressible_stokes/production_integration/geoid/run_volume_checks.py \
  --aspect "$PWD/build-adjoint-release/aspect" \
  --plugin /tmp/aspect-integration-p3/prototype-release/libinstantaneous_compressible_prototype.release.so \
  --output /tmp/aspect-integration-p3/volume
```

Volume-only 两个方向的实际 gradient 都是 `-0.004173628333750151`，central FD 为
`-0.004173628333747469`，absolute error `2.6819e-15`，两级 Taylor orders 分别约为
`2.000000000003` 和 `1.999999999955`。Eta gradient 和 eta 扰动的 objective difference
均精确为零。这是固定材料状态依赖下 volume-only 分支的结果，不推广到依赖 Stokes state
的 density law。

所有数值结论、原始日志/PRM/environment、memory guard traces 和逐文件 archive hashes
保存在本批 `validation_2026-12-04/`。冻结学习包、tag 与历史报告不修改；本批不删除其他
运行输出。下一步是 backend/control 与 workflow/参数接线，不将它们视为已经集成完成。

本批 `experiments.tar.gz` 包含 1245 个记录，涵盖实际输入、环境、输出、编译配置和
guard traces；排除 binaries 与重复的全默认参数 dumps。记录器强制验证与冻结版的上述
数值相等关系，并复核 archive 的逐文件 SHA256：

```sh
python3 benchmarks/adjoint_compressible_stokes/production_integration/geoid/record_validation.py \
  --runtime /tmp/aspect-integration-p3 --output /tmp/geoid-evidence-new
```
