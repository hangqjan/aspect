# 第一批正式化：pressure normalization — 2026-12-04

## 本批完成的范围

- 主源码新增 `aspect::Adjoint::PressureNormalization<dim>`，位于
  `include/aspect/adjoint/operators/pressure_normalization.h` 和对应 `.cc`。
  复用已有 `StokesAdjointSolver::pressure_mean_functional()`，没有新增 forward 离散。
- 正式 API 为 `forward`、`jvp`、`vjp` 与只读 mean/constant/target accessors。
  参数是 **owned full-system physical-coordinate vectors**；pressure scaling 和
  constraint pullback 仍由 caller 执行，不能重复应用。
- 删除 `adjoint_consistency/normalization_audit.h` 中那份类实现，保留独立 native
  FD/affine/pairing 检查函数。`Prototype` 直接 include 主源码 header，不再依赖该测试 header。
- 保留 native `Simulator::normalize_pressure`、生产默认与全部原有 workflow guards。
  算子进入正式模块不等于 spherical CBF/geoid/optimizer 已全部进入 framework。

## 数学及支持合同

`N(x)=x+n*(target-F^T*x)`；`N'(v)=v-n*(F^T*v)`；
`N'^T(q)=q-F*(n^T*q)`。不是将 Stokes RHS 投影到 transpose range。

支持 surface/volume、continuous non-melt pressure、独立 velocity/pressure blocks，
不允许 constrained pressure DoFs。最后这一检查避免把已有 **condensed** mean 当成有
hanging/periodic pressure 的 full-state mean。Velocity constraints 不由该算子施加。

构造与操作是 collective；输入必须是匹配当前 owned partition 的 full vectors。
缓存 F 后，mesh/mapping/DoF/constraints/normalization configuration 变化必须重新构造。
不是为一般任意变化 geometry 提供持久有效的 state record。

```cpp
aspect::Adjoint::PressureNormalization<dim> normalization(simulator);
auto pre_normalization_seed = normalization.vjp(physical_objective_seed);
// Caller: E^T and physical-to-algebraic pressure scaling, each exactly once.
```

## 实际验收结果

本批执行 Release 全量主程序重建（4 个编译进程），不是只构建一个替代 kernel。
正式算子由主程序链接，测试插件与 prototype 均调用同一套实现。

| 检查 | 结果 |
|---|---|
| 2D Box / 3D shell × surface/volume × MPI 1/2 | 8/8 通过 |
| Native forward vs independent affine map | 最大 norm error `8.1191e-15` |
| JVP/VJP pairing | 最大 absolute error `0` |
| Native vector FD vs JVP | 最大 norm error `3.5225e-9` |
| Native scalar FD vs VJP | 最大 absolute error `1.0119e-8`，沿用既有相对/绝对阈值 |
| Pressure-coordinate scaling pairing | 最大 absolute error `2.2204e-16` |
| API | 错误布局/真正 ghosted input 拒绝；primal state 不变；idempotence/target mean/constant direction 检查通过 |
| 原型六类 objective、eta/rho/mixed reduced Taylor | 18/18 通过 |
| 与冻结 v1 的 gradient、FD、Taylor orders、raw/augmented residual 比较 | 18 组所有列差为 `0` |
| Full-geoid 基准 objective | 与冻结 worked example 逐位相同 |
| 两参数 density inversion | 9 次接受迭代，11 次 evaluations，所有参数/loss/gradient 逐位相同 |
| 原相关回归 | 16 cases / 1009 assertions 通过，未修改原 unit tests |

独立 N 测试使用 native `no Advection, no Stokes`、匹配的 Simple/incompressible 配置，
仅初始化 FE state 并检查 state operation。完整 compressible solve/CBF/geoid/optimization
另由原型全套重求解验证。**MPI 结论只适用于该 N 算子，不表示整个 sphere adjoint 已分布式化。**

Successful full prototype runtime tree 峰值约 250.5 MiB，N 测试约 139.1 MiB；
主程序编译树峰值约 3090 MiB。RSS sum 会重复共享页。这些不是历史客户端 80G 根因已修复的证明。

## 测试夹具修正与失败数据

全部保留在本批证据 archive，未将早期失败覆盖成成功：

1. 最初用自然 locally-relevant sets 构造“ghost”输入，但 tiny mesh/空 rank 未必真的有
   overlapping entries；改为显式 full overlap，并断言 fixture 确实 ghosted。
2. 初版沿用 `Controlled` 材料，其 initial-pressure assert 针对 surface target；独立 volume
   测试不应依赖这个 fixture，改为单独的 native state-operation 测试。
3. 其中一个过渡版本将 incompressible Simple 与 compressible mass 搭配，在 native 参数
   校验阶段失败；异常报告路径触发内存 guard，测试树被停止，未放宽内存限制。
4. 3D MPI state-unchanged 检查曾直接做 owned-minus-ghost subtraction，Trilinos 拒绝 map
   不匹配；现先 import 到相同 owned layout 再比较。这是测试比较的问题，N 的 native
   FD/pairing 当时已经通过。
5. 测试插件关闭昂贵的异常 stack symbolization，保留完整异常消息，避免失败 fixture
   输出路径占用过多内存；正式算子与主程序的异常处理没有因此修改。

最终为 `operator-checks-v6`。成功的 API/FD/Taylor 阈值没有因这些失败而放宽。

## 复现

重建主程序后，将本目录与原 prototype 分别配置到独立 plugin build 目录：

```sh
cmake -S benchmarks/adjoint_compressible_stokes/production_integration/normalization \
  -B /tmp/aspect-integration-p1/audit-release \
  -DAspect_DIR=/absolute/path/to/aspect-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/aspect-integration-p1/audit-release -j 2
python3 benchmarks/adjoint_compressible_stokes/production_integration/normalization/run.py \
  --aspect /absolute/path/to/aspect-build/aspect \
  --audit-plugin /tmp/aspect-integration-p1/audit-release/libpressure_normalization_integration.release.so \
  --output /tmp/normalization-checks-new
```

完整原型仍用 `instantaneous_prototype/run.py --suite all`，显式设置
`PROTOTYPE_REPRESENTATIVE='weighted mass'`，插件必须重新编译并匹配主程序 build type。
实际 commands/PRM/environment、成功及失败日志、memory traces 均在下述 archive。

## 精简证据与清理

`validation_2026-12-04/` 保留可直接查询的 summaries、baseline comparisons 与 metadata。
1309 个原始记录打包在 `experiments.tar.gz`，逐文件 SHA256 与 archive SHA256 均已核对。
不再提交上千个松散运行输出。每个 case 保留实际输入 `run.prm` 与 environment；
native 全默认参数 dump 仅保留两个代表配置，排除重复 `parameters.json/original.prm`。

历史 v1 重复展开数据与重复 assembled tar 已在全部 2777 个文件/四分片校验后清理，
保留原始 metadata、恢复 README、四个 immutable tracked parts、报告与学习包；
本批没有删除原回归、旧 unique Cartesian 数据或无关 benchmark。
详见上一级 `CLEANUP_RESULT.json`。

## 下一批

继续处理 CBF actual write-map / observation operator 到现有模块的迁移，然后是 geoid
composition 和 workflow。Weighted representative eta 修正仍只有专用方向 scalar，
尚未形成完整 P0 dual；这一缺口、本来未验收的 MPI/full workflow 和所有延期数学研究不在
本批中冒充完成。
