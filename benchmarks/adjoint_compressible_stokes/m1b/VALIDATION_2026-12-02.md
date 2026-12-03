# M1b 实施与验证记录

日期：2026 年 12 月 2 日。分支：`adjoint-compressibility`。提交基线：`f8928cc5b078a45588024a671ec50310389eafaf`，本阶段代码保留在工作区。

## 实施结果

新增 `stokes_coefficient_vjp.h/.cc`，按实际 forward assembler 的精确动态类型绑定局部残差导数：

- 基础 Stokes：加性黏度和浮力材料密度的输出 VJP。
- 可压缩应变修正：独立累加 `-2/3 div(u) div(ell_u)` 黏度贡献。
- 隐式参考密度：独立返回参考密度与深度导数的采样值 cotangent，使用实际 `rho0_z/rho0` 形式。
- log 黏度控制：在积分点上乘以实际黏度，再交给后续控制空间投影。

接口采用 `R=Kx-b`，返回 `ell^T R_y`，积分权重只乘一次。目标函数符号、全局映射、材料输入链式求导、FE 散射和 Riesz 转换由外层负责。采样参考态 VJP 不表示参考态插件参数反演已经实现。

工厂接收实际 forward assembler 实例；未知类型和未注册子类不能自动继承已知导数。预条件器不作为物理残差求导，pressure compatibility 保留为外层全局操作。清单过期、相同地址换成不同类型、重复物理项、不完整能力、不支持的 base 选项、边界项和平均化采样会报错。适配器异常、输出尺寸破坏及非有限结果不会把部分导数写入调用方。

## 构建检查

Debug、Release 及匹配的测试插件均编译、链接通过，使用 `cmake --build ... -j 6`。本机为 8 CPU、16 GiB 内存；工具链为 Apple clang 21.0.0、deal.II 9.6.0、Open MPI 5.0.7。

本次通过独立新文件接入现有 source discovery，没有修改生产 CMake 配置。M1a 验证记录中九个源文件的 SHA256 与本阶段结束时一致；已有工作区注释与实验文件保留。

## 独立有限元残差检查

在 Debug 与 Release 中分别执行：

```sh
./aspect --test '[stokes-coefficient-vjp]'
mpiexec -n 2 ./aspect --test '[stokes-coefficient-vjp]'
```

均通过 7 个测试、每 rank 702 条断言。每个进程包含 540 次局部方向差分比较：

- 2D/3D 非单位矩形单元，Q2/Q1 混合有限元。
- 独立组装局部稠密 `K,b`，用显式三维应力分量构造 oracle，未调用候选 VJP/helper。
- 基础项、应变修正、隐式参考项，以及相应组合。
- 压力缩放 `0.2 / 1 / 7`；加性黏度、材料密度、参考密度、参考密度深度导数、log 黏度和混合方向。
- 差分步长 `1e-3 / 2e-4 / 4e-5`。

最大缩放误差为 `1.244e-8`。它包含 log 参数的有限步长截断误差。另验证了 pressure-only 种子、加法累积、无关材料种子保留、插件显式注册、地址复用、非法输入、异常与错误尺寸的事务性回退。

用可选测试环境变量 `ASPECT_M1B_FD_CSV_DIR` 导出逐次结果。每个维度/rank 各有独立 CSV，拒绝覆盖已有文件。Debug/Release、单进程/双进程共归档 12 份 CSV、3240 行比较记录；其中双进程重复了同一局部 oracle，用于检查各 rank 的执行一致性。

## 实际 forward assembler 交叉检查

`run_forward_check.py` 运行 Debug/Release × 2D/3D × 不可压缩/可压缩隐式参考态 × MPI 1/2 的 16 组模型，均通过，共 480 次实际 forward assembler 差分比较。最大缩放误差为 `4.836e-10`，所有模型使用非单位压力缩放 `2.3`。

检查使用 ASPECT 实际初始化的 assembler 对象，在独立 Scratch/CopyData 中重组装 `Kx-b`，逐项扰动黏度、材料密度、参考密度、参考密度深度导数与 log 黏度，再和 VJP 收缩比较。生产矩阵、RHS 和状态未被测试修改。

全局静水模型用于初始化真实机制；验证状态为非零散度的合成 FE 向量，避免用零流动建立空泛导数验证。全局 compatibility helper 的投影和压力规范不包含在这项局部检查内。

## 相关回归检查

Debug、Release 分别执行：

```sh
./aspect --test '*adjoint*,*initial-temperature*,*geoid*'
```

均通过 24 个测试、1287 条断言，包含本阶段新增的 7 个测试。日志保存在 `validation/*regression.log`。

## 数据与收敛图

`validation/metadata.json` 保存源码指纹、工具链、测试计数与 16 组实际 assembler 结果。原始 CSV、构建日志、单元日志及模型结果 JSON 位于 `validation/`。

`validation/local_fd_convergence.png` 展示两种构建的局部 log 黏度和参考密度采样误差。log 黏度在所示区间呈现中心差分的二阶趋势；参考密度采样误差已接近 `1e-12` 的舍入平台，不据此宣称继续缩小步长仍会单调改善。该图反映局部系数导数，不是 reduced-objective Taylor 检验。

## 后续阶段

M1b 已完成局部系数/采样 VJP 及其独立和真实 forward 交叉验证。现有可压缩伴随入口限制保持有效。

下一阶段 M2a 建立约束消元后的离散矩阵、真正转置作用、左右 nullspace、compatibility 和 gauge 的独立代数 oracle；在其通过前，不把当前局部 VJP 当作完整可压缩 reduced gradient。CBF、geoid 和时间反演接入按后续里程碑实施。
