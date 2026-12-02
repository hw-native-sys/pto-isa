# SuperNPUBench PTO-C CPU-SIM 验证套件

本文档介绍在 Linx PTO-C CPU 仿真器（`PTO_CPU_SIM_TARGET_LINX`）上构建、运行并校验 `SuperNPUBench`（`benchmark/one-level-arch`）算子与端到端用例的验证框架及源码迁移适配层，同时支持与原生 Linx 工具链及 `SuperScalarModel`（`gfrun`）进行配对 A/B 对比。

## 目录与组件

| 路径 | 作用 |
| --- | --- |
| `tests/cpu/test_linx_supernpubench.py` | 清单驱动运行器，支持在 `cpu` 与/或 `upstream` 路径上编译、运行并做数值比对（共 612 个 `one-level-arch` 配置） |
| `tests/cpu/test_linx_runners.py` | 针对状态判定、源码迁移规则、命令行校验及 C++ `bench_ptoc` 桥接层的单元测试 |
| `tests/cpu/linx_supernpubench/cases.json` | 固定的 612 项用例清单，覆盖 42 个活跃 `kernel/` 与 `solution/` 测试目录、PE 数及数值容差 |
| `tests/cpu/linx_supernpubench/host_adapter.py` | 确定性源码迁移器，将旧版设备侧接口写法转换为 `<pto/pto-inst.hpp>` 并输出 `host-adapter.patch` |
| `tests/cpu/linx_supernpubench/bridge/benchmark_ptoc.hpp` | 基于 `<pto/pto-inst.hpp>` 构建的主机端 C++20/23 桥接辅助函数（`bench_ptoc::*`） |
| `tests/cpu/linx_supernpubench/bridge/common/pto_tileop.hpp` | 兼容转发头文件，供未改写的基准公共头文件将 `#include <common/pto_tileop.hpp>` 转发至 `<pto/pto-inst.hpp>` |
| `tests/cpu/linx_supernpubench/cxx.py` | 编译器包装脚本，调用 `LINX_HOST_CXX` 并通过 `objcopy` 将目标文件中的 `main` 重命名为 `supernpubench_main`，供多 PE 启动器调用原始 `main()` |
| `tests/cpu/linx_supernpubench/launcher.cpp` | 多 PE 主机启动入口，注册模拟全局内存映射区并通过 `pto::linx_cpu::runCore` 在 `PES` 个协同线程上执行 `supernpubench_main()`（可选导出内存映射区结果） |
| `tests/cpu/linx_supernpubench/benchmark_oracles.py` | 输入生成器、嵌入式符号汇编生成及 PyTorch/NumPy 参考真值校验器 |
| `tests/cpu/linx_supernpubench/results.py` | 单路与双路 A/B 状态评估逻辑（`NUMERIC_PASS`、`RUN_OK_UNCHECKED`、`BUILD_FAIL`、`NUMERIC_FAIL` 等） |
| `tests/cpu/linx_supernpubench/benchmark_adapter.cpp` | 独立 C++ 单元测试，覆盖 `bench_ptoc` 各桥接原语 |

## 源码迁移与桥接设计

上游 `SuperNPUBench` 仓库在磁盘上保持原样不修改。当启用 `--routes cpu` 时，`host_adapter.py` 将 `benchmark/one-level-arch` 复制到 `<output-dir>/host/`，并将全部迁移改动记录到 `<output-dir>/host/SuperNPUBench/benchmark/host-adapter.patch`：

- **公共头入口**：将 `#include <common/pto_tileop.hpp>` 统一迁移为 `#include <pto/pto-inst.hpp>`（配合 `-D__CPU_SIM -DPTO_CPU_SIM_TARGET_LINX`）。
- **Tile 切分与组装**：将旧式 `TPARTVIEW` / `TileArray` / `TASSEMBLY` 改写为 `pto::TileReader`、`pto::TileWriter` 及 `bench_ptoc::slot` / `bench_ptoc::prefix`。
- **谓词与选择指令**：通过 `bench_ptoc::compare`、`bench_ptoc::select` 与 `bench_ptoc::select_scalar` 将数值掩码式 `TCMP` / `TCMPS` / `TSEL` / `TSELS` 映射到 `pto::PredicateTile`。
- **可写位重解释**：将可写 `reinterpret_tile` 别名转换为基于 `bench_ptoc::bits_copy` 与 `pto::TMOV` 的读-改-写流程。
- **聚集 / 离散 / 原子比较交换**：适配按行索引的 `MGATHER`（`bench_ptoc::gatherRows`）、`uint16_t` 字节偏移 `MSCATTER`（`bench_ptoc::scatterNarrow`）以及 `FP32` 按位 `MGATHER_CAS`（`bench_ptoc::casBits`）。
- **标量位载体与类型特征**：将 `__*_STORAGE(x)` 宏映射为基于 `std::bit_cast` 的 `bench_ptoc::storageBits(x)`（兼容编译器内建 `__bf16` / `_Float16`），并为 `type_traits` / `tile_type_traits` 补全 `pto::linx_cpu::` 限定。
- **主机侧同步与结束寄存器**：将 `__builtin_linx_sync_core()` 映射为 `pto::linx_cpu::syncCore()`，并通过 `bench_ptoc::writeFinisher` 校验测试结束状态码。

## 环境依赖

- **C++ 编译器**：支持 C++20/C++23、`_Float16` 与 `__bf16` 的 GCC 14+ 或 Clang（例如 `g++-15`）。
- **Python 3.10+**：安装 `numpy`、`ml_dtypes` 与 `torch`（CPU 版），用于生成输入与计算参考真值。
- **Linx CPU-SIM 头文件**：可直接使用包含 `include/pto/cpu/linx/pto_instr.hpp` 的当前仓库，或通过 `--pto-isa /path/to/pto-isa`（或环境变量 `PTO_ISA_ROOT`）指定头文件根目录。

## 运行单元测试

运行验证框架自检单元测试（覆盖 `results.py`、`host_adapter.py`、CLI 参数校验及 `benchmark_adapter.cpp`）：

```bash
python3 tests/cpu/test_linx_runners.py -v
```

若当前分支尚未合入 `include/pto/cpu/linx/`，可通过 `PTO_ISA_ROOT` 指定提供 Linx CPU-SIM 头文件的仓库路径以一并编译运行 `benchmark_adapter.cpp`：

```bash
PTO_ISA_ROOT=/path/to/pto-isa LINX_HOST_CXX=g++-15 python3 tests/cpu/test_linx_runners.py -v
```

## 在 CPU-SIM 上运行 SuperNPUBench

运行指定的冒烟与数值校验用例：

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0

python3 tests/cpu/test_linx_supernpubench.py \
  --benchmark /path/to/SuperNPUBench \
  --pto-isa /path/to/pto-isa \
  --routes cpu \
  --compiler g++-15 \
  --ids N0001,N0006,P0001,P0009 \
  --jobs 8 \
  --output-dir /tmp/linx-snb-smoke
```

运行全部 612 个清单配置（可通过 `--input-dir` 复用冻结输入，或通过 `--sanitize` 开启 ASan/UBSan 检查）：

```bash
python3 tests/cpu/test_linx_supernpubench.py \
  --benchmark /path/to/SuperNPUBench \
  --pto-isa /path/to/pto-isa \
  --routes cpu \
  --compiler g++-15 \
  --jobs 16 \
  --timeout 240 \
  --output-dir /tmp/linx-snb-full
```

## 输出产物说明

每次运行会在 `--output-dir` 下生成：

- `provenance.json`：基准仓、`pto-isa` 头文件、适配脚本及编译器的 Git 提交号与 SHA-256 指纹。
- `host/SuperNPUBench/benchmark/host-adapter.patch`：主机侧迁移所做全部源码变换的统一补丁。
- `inputs/<ID>/`：生成的二进制输入文件与 `golden.npy` 参考真值。
- `results/<ID>/<route>/`：`build.log`、`run.log`、编译产物 `.elf` 以及 `result.json`（含完整命令、退出码、输入哈希、最大绝对/相对误差与最终状态）。
- `results.json`：状态汇总计数、来源指纹元数据及逐例结果记录。
