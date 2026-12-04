# 正式化与清理边界 — 2026-12-04

本次需求允许考虑将 experimental functionality 逐步正式化，并整理测试/运行目录。
冻结 tag 和原始证据仍保留；下表是实际源码与目录核查后的迁移清单。
第一批现已完成 normalization 算子的正式化和迁移等价性验收，见
[第一批报告](normalization/README.md)。第二批将球壳 native CBF VJP 归入已有
`ConservativeCBF`，见 [CBF 迁移报告](cbf/README.md)。第三批将 geoid composition 迁入
`adjoint/operators`，见 [geoid 迁移报告](geoid/README.md)。第四批将 bounded serial transpose
迁入已有 `StokesAdjointSolver`，见 [backend 迁移报告](backend/README.md)。第五批将已有 partial
representative viscosity 修正归入 typed P0 control covectors，见 [control 迁移报告](representative/README.md)。
第六批新增 accepted-state RAII capture，并将 prepared reverse stage 归入既有 workflow，见
[state/workflow 迁移报告](workflow/README.md)。默认 `run()` 的 initial-context provider、objective
physical-seed capability、参数及 optimizer 仍待接线；不将 prepared stage 视为完整 production admission。
清理仅涉及经过完整逐文件校验的重复展开数据/assembled tar，见 `CLEANUP_RESULT.json`。

## 沿用已有模块

| 临时实现 | 归入已有职责 | 迁移要求 |
|---|---|---|
| `NativePressureNormalization` benchmark wrapper | `adjoint/operators`；复用 `StokesAdjointSolver::pressure_mean_functional` | 保留 native N、JVP/VJP 和 physical/algebraic 约定；不改 Simulator normalization |
| `NativeCBFPrototype::apply` | 已迁入现有 `ConservativeCBF` / typed `CBFMaterialCovectors` | 球壳 actual writer map、mass inverse、mean、state/direct material paths 已正式化；测试 adapter 仅分发，错误 mutation oracle 保留在 benchmark；未引入新的 curved forward recovery |
| `Prototype::geoid` | 已提取 `ConventionalGeoidOperator`，复用 harmonics/`DensityGeoidOperator` 与 CBF typed covectors | volume/surface/CMB seed 组合与 face-average-density direct path 已正式化；现有 `GeoidObjective` workflow 接线留待后续；不拿旧 cell-average kernel 冒充 CG1 dual |
| plugin dense transpose | 已迁入 `StokesAdjointSolver::solve_serial_conservative_transpose` | 显式 bounded serial backend，与 distributed Cartesian backend 分开 admission；保留 raw/augmented diagnostics 和 3500-free-DoF pre-allocation guard；未接默认 workflow |
| weighted-mass representative correction | 已迁入 `ConservativeCBFControls::weighted_representative_viscosity_vjp` | 既有 partial correction 返回完整 cell-coordinate additive/log-viscosity dual；多方向 FD/Taylor 已验收；state capture、通用 optimizer 仍待接线，不开展 generalized representative pullback |
| `Controlled` 合成材料与 d1/d2 basis | benchmark material/control adapter | 合成 truth、target、方向和扰动留在 benchmark；可复用 control-space sampling 才进入 operators/control API |
| material static before/initial Stokes pointers | 已迁入 `InstantaneousStokesStateCapture` | 一次性 arm/accept、failure invalidation、RAII slot disconnect；initial-denormalized 输入仍由 caller 提供，fixture 的初始场规则不泛化 |
| `Prototype::execute` 的反向编排 | 已迁入 `InstantaneousStokesWorkflow::evaluate_prepared_conservative_state` | 正式 prepared stage 集中 N^T/E^T/scaling、backend 与 typed controls；不另建 manager，默认 `run()`/Objective capability 接线仍待完成；保留原 ScopedSimulatorState/assembled view 职责 |
| `PROTOTYPE_*` environment-only 物理配置 | 现有 `Adjoint` ParameterHandler 参数组 | 显式选择受支持 objective/control/backend；默认行为保持不变；非法组合明确拒绝 |
| SciPy 两参数优化 | 保留 small independent benchmark；后续接现有 optimization 模块 | 不将 initial-temperature ROL control 直接重命名为 material control；保留独立 reference oracle |

每批迁移只移动一个职责，先对比冻结版本的 value/VJP/residual，再移除重复实现。
当前建议顺序：normalization → CBF operator/write map → geoid objective → solver/control
adapter → workflow/参数 → optimizer。详细估计仍见 milestone_v1/PRODUCTION_INTEGRATION.md。

## 测试与输出不能混为一类

1. **保留正式回归：**现有 unit_tests、不可压缩/Cartesian regressions、固定状态 FD、
   mutation、完整 reduced Taylor 与最小 synthetic inversion。这些仍负责发现遗漏导数。
2. **迁移后收敛 harness：**同一份数学检查可统一 driver、PRM 和 CTest 入口；只删除重复的
   临时启动代码，不通过减少验收范围让目录变小。旧版本由 frozen commit 可恢复。
3. **归档研究原型：**右零模、曲面求积/CBF 候选、representative ablation 等独立研究，
   保留报告、关键数据、复现源码与 manifest，移出日常入口；不把它们作为本轮功能任务。
4. **可清理再生输出：**重复展开的 archive、per-case 完整 parameters.json、重复日志/
   caches、编译产物。先验证 archive 中逐文件 hashes，再删除相同的展开副本；保留检索说明。
5. **不碰无关用户数据：**其他 benchmarks、scratch、已有反演结果，不因本次整理统一删除。

## 本机核查结果

清理前数量、字节与分类见 `CLEANUP_INVENTORY.csv`。其中约 466 MiB 的 prototype 展开证据
有完整 tracked 分片，已逐文件校验后删除重复展开副本；加上重复 assembled tar 共回收约
589 MiB，保留恢复说明。其余约 2.2 GiB Cartesian q1_validation、185 MiB native graph 和
110 MiB shell checkpoint 只有 metadata 被 Git 跟踪，**不能认为 metadata 等于完整备份**。
这些目录必须另做可验证归档后，才成为可删除副本。

学习包直接从指定 parent/baseline commit 导出源码，与当前 working-tree 迁移解耦。
因此可以先完成历史教学材料，也可以在不改冻结版本的情况下开展后续工程整理。
