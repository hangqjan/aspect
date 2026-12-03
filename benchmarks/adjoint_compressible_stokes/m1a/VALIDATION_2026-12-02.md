# M1a 实施与验证记录

日期：2026 年 12 月 2 日。分支：`adjoint-compressibility`。基线提交：`f8928cc5b078a45588024a671ec50310389eafaf`，本批改动保留在工作区。

## 已完成的实施范围

按用户提供设计中的“First independently reviewable coding task M1a”完成第一批实现。用户规范原样保存在 `doc/research/adjoint_compressibility_2026-12-02/implementation_specification.tex`。

- 新增纯函数 `stokes_strain_pair`，保留二维平面运动所用的三维 `1/3` 应力修正；生产计算点尚未迁移到该 helper。
- 新增精确动态类型注册表与只读 `StokesTermInventory`，记录实际列表、顺序、出现次数、重复项、物理或辅助域、稳定 ID、版本和 reset generation。
- 在 forward `set_assemblers()` 的 signal 与初始化之后采集清单。标准六类项可识别；未知类型、未知子类、重复项及 base assembler 内的未验证选项产生诊断。
- 预条件器单独标记为 solver auxiliary；pressure compatibility helper 标记为 global auxiliary。
- 清单是值快照，不拥有 assembler，不执行求导，不改变 forward 项的激活。MPI 一致性检查由测试显式调用。

本阶段保留现有可压缩伴随入口限制。M1b 的材料/参数 VJP 与 M2 的真正转置求解、左右 nullspace、compatibility 和 gauge 属于后续阶段。

## 构建检查

Debug 与 Release 完整构建及显式 2D/3D 模板实例化均通过。编译器为 Apple clang 21.0.0，deal.II 9.6.0，Open MPI 5.0.7。

本机既有 build 配置使用 `/usr/bin/c++`，首次 Release 链接缺少 MPI 库；在两个本地 build cache 中追加 `CMAKE_EXE_LINKER_FLAGS=-L/opt/homebrew/Cellar/open-mpi/5.0.7/lib -lmpi` 后通过。仓库生产 CMake 与依赖版本保持原状。最终增量构建日志见 `validation/build-release-test-fix.log`、`validation/build-debug-current.log`。

## 新增单元检查

两种构建分别执行：

```sh
./aspect --test '[stokes-inventory]'
mpiexec -n 2 ./aspect --test '[stokes-inventory]'
```

均通过 4 个测试、每 rank 223 条断言。覆盖二维 `I2` 的 `2/3` 正确结果及 `2/9` 错误对照、2D/3D 随机对称张量与独立三维嵌入 oracle、纯剪切、signal 式插入/替换、未知子类、重复实例、列表移动、reset、注册冲突、内部选项与故意制造的跨 rank 清单差异。

预期异常测试通过 `ExceptionBase::print_info` 核对相同的诊断内容，避开本机 `ExceptionBase::what()` 的堆栈格式化资源问题。该调整仅在测试中，不抑制生产异常或全局堆栈设置。

## 实际 signal 与 forward 检查

`run_inventory_check.py` 在 Debug/Release、2D/3D、MPI 1/2 进程的 8 种配置中，各运行 probe 关闭和开启两次，共 16 个模型运行。全部通过：

- 通过真实 `set_assemblers` signal 插入未知零贡献项；清单与初始化后的实际列表匹配，插件已初始化。
- 清单在所有 rank 上一致，未知贡献得到诊断。
- 每种配置插入前后的全部 15 列 forward 统计值一致。

命令与参数模板见本目录 README；四份结果 JSON 保存在 `validation/*signal*.json`。

## 相关 adjoint 回归检查

两种构建分别执行：

```sh
./aspect --test '*adjoint*,*initial-temperature*,*geoid*'
```

均通过 17 个测试、585 条断言，其中包含新增的 4 个测试。日志保存在 `validation/release-regression.log` 和 `validation/debug-regression.log`。

## 既有模型数值对照

历史 `build-release/aspect` 自报编译 SHA 为 `6969d30bb`。它提供历史二进制对照；当前 Debug/Release 均从本批 `f8928cc5b` 工作区重建。历史基线的专题单元检查为 13 个测试、362 条断言，见 `validation/baseline-unit.log`。

历史二进制与当前 Release 的 2D/3D box 各 15 列统计值完全一致。既有 `adjoint_dynamic_topography_2d_spherical` 模型在历史二进制与当前 Release 中，目标值和 780 行核输出逐字一致；文件 SHA256 为：

```text
c0f8848f8632c32abf3189b3a494f647d94efe747647bf869b2c7871e8f09d33
```

当前 Debug 与 Release 的该目标相对差为 `2.19e-15`；四类核按各字段最大绝对值缩放后的最大差为 `4.00e-13`。逐字段结果见 `validation/debug-release-topography-comparison.json`。

## 后续实施边界

M1a 已验证的内容是应变收缩 helper、物理项识别和只读采集，以及现有不可压缩路径回归。可压缩控制梯度的 FD/Taylor、可压缩转置求解、CBF 修正及时间反演尚待对应里程碑实现与验证。完整源码指纹、工具链、历史二进制来源与检查范围见 `validation/metadata.json`。
