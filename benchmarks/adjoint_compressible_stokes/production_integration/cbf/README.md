# 第二批正式化：native CBF VJP — 2026-12-04

## 实现边界

球壳 native CBF pullback 归入已有 `aspect::Adjoint::ConservativeCBF<dim>`，
不新增 observation discretization、objective manager 或 forward assembler。
`apply(seed,boundary)` 对 native Box 保留已有实现，对 native SphericalShell 调用
私有 `apply_native_shell`。正式接口没有“关闭 compressible correction”的参数。

主要源码：

- `include/aspect/adjoint/operators/conservative_cbf.h`：沿用
  `ConservativeCBFResult` / `CBFMaterialCovectors`，增加 native replay error diagnostic。
- `source/adjoint/operators/conservative_cbf.cc`：原型已验证的球壳实际写入图及全部
  state/direct material VJP。既有 Box 分支的数值计算保持不变。
- `instantaneous_prototype/native_cbf_vjp.h`：仅保留小型测试 adapter，正常求导调用正式
  `ConservativeCBF`，不再独立承载正确导数实现。
- `instantaneous_prototype/native_cbf_mutation.h`：保留 frozen v1 算法作为刻意错误的
  negative oracle，只允许遗漏 compressible correction 的调用。它依赖 benchmark，
  正式模块不 include 它。保留这一独立错误实现是为确保 mutation tests 继续能失败，
  不能用它计算有效梯度。

正式 framework 的 Cartesian objective/workflow admission guards 未扩展；本次将算子
实现正式化，完整 spherical workflow/backend/control/optimizer 集成仍未完成。

## 实际 computational graph

对一个 surface 或 CMB 的 nodal topography seed：

1. 按 native postprocessor 的 locally-owned cell / face / component 遍历顺序回放
   insert 写入，使用相同 distributed vector 的 tag 写入得到实际 writer。
2. 汇集共享节点的总材料密度 trace，检查连续性；只向选中的 writer 发送该节点 seed，
   不将 seed 平均到多个法向 trace，也不以人为选择的 minimum-rank writer 替换 forward。
3. 反传 `h = sign*(-t_recovered dot n - boundary_mean)/(g*(rho-rho_ext))`。
   法向、重力、mapping 和 mesh 固定；分别累加 denominator density、exterior density、
   boundary-mean pressure 和 recovered-vector seeds。
4. 通过同一 diagonal boundary mass 的 inverse transpose，反传到 raw residual。
5. 对 raw residual 的体积分求 state VJP，包括 pressure 与 compressible strain pair；
   使用既有 Stokes coefficient pullback 输出 volume viscosity/density covectors。
6. support-point density 与 volume quadrature material covectors 保持独立，交给既有
   control-space pullback 累加至同一控制空间。
7. Pressure normalization transpose、constraint transpose、pressure scaling 与 transpose
   Stokes solve 由上层依次处理，不在 CBF 内重复应用。

从实际 native cache 的 recovered-vector samples 重放 h，并要求最大绝对 discrepancy
小于 `1e-10`；诊断存入 `result.native_replay_error`。该检查不意味着 native CBF 已具有
pressure gauge invariance。

## 明确的支持范围

- conservative reference-density baseline，Q2 velocity / Q2 temperature carrier；
- uniformly refined、nonperiodic native shell，top/bottom 位于不同 cell layers；
- native dynamic-topography 与 boundary-pressure postprocessor cache 已更新；
- frozen material-state dependencies、fixed mesh/mapping/gravity、明确 pressure gauge；
- 安全非零 density contrast/gravity、边界总材料密度有一致 trace；
- 完整球壳端到端验收为 3D、MPI1；不承诺跨 MPI partition 的 native writer 选择不变。

共享节点 density trace 的 rounding bound 沿用原型 `4096*epsilon*scale`，不因此支持
P0/DG density denominator。连续 perturbation 也不能修复不连续 background density。
材料 covectors 含 cell iterators，生命周期限于当前 mesh。

没有新增 forward 离散、RHS projection、residual correction、法向恢复方案或压力 coupling。
延期的 right-nullspace / generalized representative pullback 不在本批中展开。

## 验证及复现

| 实际检查 | 结果 |
|---|---|
| 六类 fixed-state VJP / FD / mutation gaps | 全部通过，与第一批逐位相同 |
| 18 组 reduced Taylor | 全部通过，gradient / FD / orders / raw 与 augmented residual 相对冻结版差值全为 0 |
| Pressure scale / initial-pressure / solver-tolerance sensitivity | 10 个对照与第一批逐位相同；保留原始差异，不宣称代表解影响恒为零 |
| 非零 density control 点 | 两个方向通过，与第一批相同 |
| 两参数 density synthetic inversion | 9 次接受迭代，11 次 evaluations，所有参数/loss/gradient 与冻结版逐位相同 |
| 原 Cartesian CBF audit | 81/81 完成，2D/3D、MPI1/2、surface/CMB、scaling 与反向重力 |
| 原相关 unit regressions | 16 cases / 1009 assertions 通过，未修改原测试 |
| 冻结学习包 | 294 source snapshots、44 framework files 与 tag 校验通过 |

完整原型共 153 次真实 ASPECT 运行，约 296.6 秒，运行树峰值 251.2 MiB；
Cartesian 审计约 98.8 秒，峰值 258.1 MiB。RSS sum 会重复共享页；这些数据不证明
此前客户端 80G 内存问题的根因已经修复。本批仅验证 Release，没有执行 Debug 重建。

本批使用 Release 主程序重建与匹配的重编译插件；完整数据见
`validation_2026-12-04/`。验证 driver 沿用原始脚本，不减少原验收项目：

```sh
cmake --build build-adjoint-release -j 4
cmake -S benchmarks/adjoint_compressible_stokes/instantaneous_prototype \
  -B /tmp/aspect-integration-p2/prototype-release \
  -DAspect_DIR="$PWD/build-adjoint-release" -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/aspect-integration-p2/prototype-release -j 4
PROTOTYPE_REPRESENTATIVE='weighted mass' python3 \
  benchmarks/adjoint_compressible_stokes/m3b/memory/guarded_run.py \
  --output /tmp/aspect-integration-p2/e2e-guard --test-limit-mib 2048 --timeout 1200 -- \
  python3 benchmarks/adjoint_compressible_stokes/instantaneous_prototype/run.py \
  --aspect "$PWD/build-adjoint-release/aspect" \
  --plugin /tmp/aspect-integration-p2/prototype-release/libinstantaneous_compressible_prototype.release.so \
  --output /tmp/aspect-integration-p2/e2e --suite all
```

Cartesian regression 需从 `m3b/CMakeLists.txt` 重建匹配插件至
`/tmp/aspect-integration-p2/cartesian/plugin-release`，然后执行：

```sh
python3 benchmarks/adjoint_compressible_stokes/m3b/run_audit.py \
  --build release --output /tmp/aspect-integration-p2/cartesian
```

原 Cartesian audit 包含故意不连续的 cell-rho diagnostic，历史 summary 中
`P0_density_trace_gate_passed=false` 是该不可支持情况的原始记录，不应改成通过。
其余 smooth-trace 检查、FD、pairing 和 compressibility mutation 必须全部通过。

`record_validation.py` 将实际日志、PRM、环境和 memory traces 压缩保存，跳过可再生的
全默认参数 dumps 与 binaries。它强制检查 18 组梯度/FD/Taylor/residual 与冻结数据
完全相同，六类 fixed-state VJP 与第一批完全相同，11 次 inversion evaluations 完全相同，
81 个 Cartesian 审计完成。Archive SHA256 与逐文件 SHA256 记录在 metadata 中。
冻结学习包、tag 及历史报告不修改；本批不额外删除其他运行数据。

本批 archive 包含 1501 个记录。复核/重新采集使用：

```sh
python3 benchmarks/adjoint_compressible_stokes/production_integration/cbf/record_validation.py \
  --runtime /tmp/aspect-integration-p2 --output /tmp/cbf-evidence-new
```

后续按原顺序迁移 geoid composition，再处理 backend/control、workflow/参数与 optimizer。
本批不将任意高维 viscosity optimization、分布式球壳或完整 production integration 视为已完成。
