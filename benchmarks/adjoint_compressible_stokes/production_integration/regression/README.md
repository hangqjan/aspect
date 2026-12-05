# 第九批：统一 CTest 与 CI 入口

日期：2026-12-05。基线为 `013f03e60` / `instantaneous-compressible-material-optimization-v1`。
本批只整理构建、回归执行和资源监控，不改动数学算子、forward 默认参数、材料参数接口或优化算法。
原第七/八批 acceptance driver、fixture 和历史数据直接复用，不重新实现 loss/VJP/FD/Taylor。

## 从主 build 使用

```sh
cmake -S . -B build-adjoint-release -DCMAKE_BUILD_TYPE=Release -DASPECT_TEST_COMPRESSIBLE_ADJOINT=ON
cmake --build build-adjoint-release --target compressible_adjoint_fixtures -j6
ctest --test-dir build-adjoint-release -L '^compressible-smoke$' --output-on-failure
ctest --test-dir build-adjoint-release -L '^compressible$' --output-on-failure
```

也可使用 `run_compressible_adjoint_tests` 和 `run_compressible_adjoint_nightly` 两个 build targets；
前者执行 5 个快速检查，后者执行全部 9 项（不是整个 ASPECT testsuite）。两者先构建相同版本的
ASPECT Release executable 和 fixture libraries。原有 unit/tests 入口继续存在，未被替换。

新选项默认 **OFF**。关闭时不注册本套 CTest，不改变原 production/test 默认选择。启用仅支持
当前已验收的 Release/serial/Epetra instantaneous 范围；双 Debug/Release installation 中也明确
选择 Release executable 和 Release plugins，不将 Debug 结果冒充已验证范围。
`ASPECT_RUN_ALL_TESTS` 仍只控制原 ASPECT testsuite，不会隐式开启本实验性套件。

单独配置 regression project 也可用于现有 build：

```sh
cmake -S benchmarks/adjoint_compressible_stokes/production_integration/regression -B /tmp/aspect-compressible-tests -DAspect_DIR="$PWD/build-adjoint-release"
cmake --build /tmp/aspect-compressible-tests -j4
ctest --test-dir /tmp/aspect-compressible-tests -L '^compressible-smoke$' --output-on-failure
```

所有 binary、library 和 output 路径都由 CMake 传入；不再要求 `/tmp/aspect-integration-p7/p8`。
示例使用现代 CTest 的 `--test-dir`；较旧 CTest 可先进入相应 build 目录再运行 `ctest -L ...`。

## 测试清单与边界

所有 test 名称都有 `compressible_adjoint.` 前缀及 `compressible` label。

| Test | 分组 | 内容 |
|---|---|---|
| contracts | compressible-smoke | 既有 coefficient/material VJP、conservative Stokes、harmonics/topography 和 initial-temperature scalar validation unit checks |
| smoke | compressible-smoke | 真实 full-geoid value/parameter gradient 与第八批参考对照；最终 fresh qualification |
| transactions | compressible-smoke | A/B/A、dimension/NaN/provider envelope rejection、Simulator/material 恢复与 final output refresh |
| exports | compressible-smoke | 原第七批 CBF 单项与 geoid+CBF typed CSV、Q1/P0 layout 与方向收缩检查；material optimizer 保持 disabled |
| rejections | compressible-smoke | 从新生成的合法 full-geoid PRM 派生原 10 类配置拒绝检查 |
| parameter_taylor | compressible-nightly | 非零参数点第二 density basis、三参数混合方向的 FD/Taylor |
| inversions | compressible-nightly | 原三类 density/viscosity/mixed full-geoid native ROL recovery |
| extras | compressible-nightly | 活动上界 KKT 和经历 rejected trials 的 mixed recovery |
| taylor | compressible-nightly | 六类 surface/CMB/mixed topography、surface/CMB/full geoid × 三类控制的原 18 组 reduced Taylor |

`-L '^compressible$'` 包含全部 9 项；`-L '^compressible-nightly$'` 仅选择后四个长检查。
Smoke 的 signature 对照使用 `1e−10 + 1e−7*abs(reference)`，用于捕获明显入口/接线改变，
不替代完整梯度验收。完整 Taylor 仍使用原 `1e−9+1e−5|g|` 和 order >1.8；原 inversion recovery、
loss、status、KKT 和 trial-rejection 检查均直接调用原 driver，没有放宽阈值。

## 每次运行和中断的行为

`run_case.py` 为每个 invocation 建立唯一的 `<case>-<random>/`，写入 `run.json`、
`guard/summary.json`、资源 trace、`checks.json` 和真实 case PRMs/logs/CSV。`<case>-latest.json`
只更新索引；旧目录不会被覆盖或删除。CTest 输出显示准确的 evidence 路径。
main binary 与全部 fixture library 的 SHA256 写入每次 manifest，便于排查 ABI/version 混用。

启动前检查 executable/library 是否存在。缺少文件会在 ASPECT 启动前失败，避免把 missing-library
错误送入耗费资源的 native stack symbolization。所有 physical parameters 仍由原 driver 的 PRM
生成；adapter 清除继承的 prototype/test-control 环境变量，固定 OMP/BLAS 为 1，并禁用源码 bytecode 写入。

每项测试使用既有 `m3b/memory/guarded_run.py`：默认 own process-tree RSS 上限 2048 MiB，
达到限制或 timeout 只终止本测试树，不杀 desktop app。CTest timeout 比内部 guard 长 20 秒，
给进程清理留出时间。`RESOURCE_LOCK aspect_compressible_serial` 让本套检查在 `ctest -j` 下
仍然串行，不叠加多个 dense transpose 的内存。其他原测试的执行策略保持不变。

本批补齐 monitor 的 SIGTERM/SIGINT cooperative cleanup，CTest adapter 将中断转交 monitor，
后者停止自己拥有的 descendants 并写明 interruption reason。独立的 `test_guard.py` 用 disposable
fake processes 验证两类信号、外层 adapter 转交以及 missing-plugin preflight；不依赖 PDE 或 desktop app。
测试不将没有运行能力的 zombie 进程误判为仍在计算，也不会清理不属于自己的进程。

## CI 配置

`.github/workflows/compressible-adjoint.yml` 沿用现有 Linux workflow 的 deal.II 9.6 backport 依赖来源。
相关 PR 默认运行快速组；手动 dispatch 可选择 smoke 或完整 nightly 组。没有新增定时 schedule，
没有在本次工作中触发 cloud job。Linux 数值结果需由真实 CI 验证，不能把本机 macOS 结果当作 Linux 验收。
workflow 保留失败时的 CTest logs/JUnit 和全部 per-invocation evidence，使用只读 repository permission。
本套不替代已有跨版本、MPI、默认/不可压缩/Cartesian 的 CI matrix。

## 保留的研究与产品缺口

本批不扩大 serial/fixed mesh/frozen materials/closed no-slip/coarse shell 的数学支持范围。
actual production material parameter providers、高维 FE metrics/regularization、distributed shell backend、
self-gravitating geoid、generalized representative pullback 等仍保持各自的后续状态。
所有旧 freeze tags、学习包和唯一历史报告/原始数据保留。测试输出继续写在 build/results 中，
不把它们混入 source tree，也不借本次整理删除尚无可靠备份的旧 benchmark 结果。

## 本机验收结果与证据

主 build 中 **9/9 CTest 全部通过**，总墙钟时间约 858 秒；最长的 18 组 Taylor 检查约 515 秒。
所有测试树的采样 RSS 峰值均低于 257 MiB。单独目录两次 smoke 运行均通过，旧 invocation 保留；
关闭选项的新 build 不注册本套测试。monitor/adapter 的 3 个独立 lifecycle tests 通过（含两类信号）。
旧数学源码与第八批相比没有修改；学习包及第八批 source/evidence verifier 也再次通过。
这些资源数据不代表历史 desktop app 内存问题已获得一般性修复。

[逐项结果](validation_2026-12-05/cases.json)、
[18 组 Taylor 数据](validation_2026-12-05/taylor-summary.json)、
[三类完整反演历史](validation_2026-12-05/inversion-summary.json)、
[活动边界和 rejected-trial 数据](validation_2026-12-05/extra-summary.json) 均可直接查询。
[metadata](validation_2026-12-05/metadata.json) 记录源文件/摘要/原始 archive SHA 以及逐项资源信息。
原始 archive 保留 root CTest、JUnit、全部 case PRM/logs/CSV、构建配置和独立目录复验结果。

```sh
python3 benchmarks/adjoint_compressible_stokes/production_integration/regression/record_validation.py --verify
```

校验不执行 PDE，也不解压落盘。初次配置中的外部 fixture install-path 警告已通过直接复用 source
消除；原 CTest post-test 文本附在 JSON inventory 后，因此登记检查使用 JSON raw_decode。
这些设置记录保留在归档中，没有隐藏数值失败或降低原验收标准。
