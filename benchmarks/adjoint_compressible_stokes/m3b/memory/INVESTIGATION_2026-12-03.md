# Codex/ChatGPT 客户端内存异常排查

## 结论与边界

用户确认此前约 80G 的指标属于 **Codex/ChatGPT 客户端**。旧进程已经退出；
现存日志未找到对应的内存峰值、OOM 或客户端崩溃记录，故不能确认其泄漏根因，
也不能声称已修复客户端。客户端为闭源应用，本次没有修改应用包、清除对话或删除缓存。

同进程反复构建/销毁新 CBF pullback、Q1 DoFHandler、控制梯度及原生 CBF 缓存的
压力测试没有出现随调用次数累积的内存增长。该结果只覆盖本次固定小网格路径，
不能排除其他客户端行为、其他求解规模或长期运行中的问题。

## 客户端实测

- 设备：Apple M1，16 GiB 物理内存；ChatGPT/Codex 26.1123.101703，build 33106。
- 重启后的主进程/renderer/codex 服务，原生 `footprint` 首次合计约 0.8 GiB，
  后续快照合计 816 MB。单个主进程当前生命周期的 peak 为 418 MB。
- 所有应用辅助进程的 RSS 求和约 1.8 GiB。RSS 求和包含共享页面重复计算，
  与活动监视器的 App Memory 和原生物理 footprint 不完全相同。
- Chromium 的 TB 级 VSZ 是虚拟地址空间预留，不能据此推断物理泄漏。
  这不否定用户先前看到的 80G App 指标。
- 当前长对话记录约 20.54 MiB、5748 条记录，最大单条约 291 KiB。
  客户端是否持续保留渲染/工具记录是待复现的假设；记录体积本身不是泄漏证据。
- 未将任何私人对话、客户端日志或诊断上传给第三方。

## ASPECT 独立对照

Debug，单 MPI rank，16 单元，3000 次循环重复原生后处理、双边界 CBF VJP、
Q1 控制空间创建/销毁和梯度计算；每次与首次密度梯度配对比较，容差 1e-10。
每轮作用域结束后用 `TASK_VM_INFO` 读取自身物理 footprint。

| 重复次数 | `leaks --atExit --nostacks --noContent` | 结果 |
|---|---|---|
| 0 | 45 allocations / 48,320 bytes | 基线 |
| 300 | 45 allocations / 48,320 bytes | 与基线相同；首末 footprint 差 16 KiB |
| 3000 | 45 allocations / 48,320 bytes | 与基线相同；首次预热后范围 64 KiB，最终重编译复测 112 KiB |

工具列出的分配根主要是 OpenMPI/PMIx、`getifaddrs`、`ompi_op_base_op_select`。
最终短循环检查（1 次）也通过，避免对不足 21 次采样错误应用预热后的范围检查。
它们在 0/300/3000 次结束时数量和字节完全相同；不能归因为新增 CBF 的逐轮泄漏。
`leaks` 因这些分配返回 1，监控包装器相应返回 2；这是明确记录的非零退出，
不是一次无泄漏扫描。ASPECT 模型、梯度一致性和 footprint 稳定性检查正常通过。
本次未启用 ASan/LSan，也未获取旧客户端 heap snapshot。

## 已落地的运行保护

`guarded_run.py` 每 0.5 秒采样，逐行刷新 CSV，不在内存中累计日志或采样历史。
默认测试进程树 RSS 上限 2 GiB、客户端 RSS 总和 2 GiB、客户端增量 768 MiB，
超限或超时只停止本次创建的测试进程树，**不终止客户端**。详细运行输出写文件，
聊天只返回摘要；编译仍最多使用 6 个 CPU。正常退出与故意超限两个保护测试已通过。
这些阈值是保守的本机验收策略，不是客户端内存占用应满足的产品承诺。

客户端匹配当前 `/Applications/ChatGPT.app/Contents/` 可执行文件路径，
测试树按实际 PID 父子关系识别，避免把求解器误算入客户端。
如果未来应用更名/改路径，需要调整该匹配；独立重挂父进程的后台任务不在保证范围内。

原始测试证据在同级 `../q1_validation/memory/` 中归档。
原始本机诊断目录：`/Users/hangqian/.codex/diagnostics/aspect-memory-2026-12-03/`。

## 未解决项

客户端 80G 根因仍开放。再次出现时需要保留同一进程的 PID、活动监视器指标名称、
原生 footprint 随时间数据及当时操作，才能区分客户端 JS/native 分配、渲染缓存、
子进程或系统压缩/swap。当前证据不足以要求用户清空历史或更改科学代码公式。
官方故障排查文档提供日志位置和反馈途径：
[Codex troubleshooting](https://learn.chatgpt.com/docs/reference/troubleshooting?translationFallback=pt-BR)。
报告问题前应检查日志中的敏感内容；本次没有自动提交反馈。
