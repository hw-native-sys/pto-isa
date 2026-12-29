# SuperNPUBench 的 Linx 对照测试

测试范围为 `benchmark/one-level-arch`。默认清单 `tests/cpu/linx_supernpubench/cases.json` 列出 642 个配置，包含构建参数和参考结果的检查方式。独立 QLI 驱动另有 3 个配置。

## 准备和试跑

在仓库根目录执行。需要 Python 3.10 或以上、NumPy、PyTorch、GNU Make 和支持 C++20、FP16、BF16 的 GNU 编译器。`PTO_ISA_ROOT` 指向提供 Linx CPU-SIM 的源码树，须包含 `include/common/pto_tileop.hpp`。设备端需要提供头文件、包含 `bin/clang` 的工具链及包含 `bin/gfrun` 的模型目录。每次运行使用新的输出目录。

```sh
export PTO_ISA_ROOT=/path/to/pto-isa
export BENCH=/path/to/SuperNPUBench
export TILEOP=/path/to/Linx-TileOP-API
export SDK=/path/to/compiler
export MODEL=/path/to/model
runner=tests/cpu/test_linx_supernpubench.py
python3 tests/cpu/test_linx_runners.py -v
python3 "$runner" --benchmark "$BENCH" --compiler g++-15 --routes cpu \
    --ids C0001,Q0014 --output-dir build/linx-sample
```

CPU 路径复制示例到输出目录的 `host` 子目录并记录 `host-adapter.patch`。迁移显式指定 Tile 行分布、保留返回 Shared 对象所需的形状、将谓词和分片改为类型化描述。设备专用的算术和寄存器操作由测试适配层处理。设备路径直接构建原示例。两端沿用相同的输入、参考结果和容差。

## 全量对照

```sh
python3 "$runner" --benchmark "$BENCH" --compiler g++-15 \
    --upstream "$TILEOP" --toolchain "$SDK" --model "$MODEL" \
    --timeout 600 --jobs 8 --require-native-passes --output-dir build/linx-pair

python3 "$runner" --benchmark "$BENCH" --compiler g++-15 --suite qli \
    --toolchain "$SDK" --model "$MODEL" --timeout 600 \
    --require-native-passes --output-dir build/linx-qli
```

独立 QLI 使用随工具链提供的头文件和示例自身的生成、校验脚本。通过 `--routes cpu` 或 `--routes upstream` 可单独运行一端。`--ids` 接受逗号分隔的配置编号。运行补充设备配置时可使用 `--input-dir build/linx-pair/inputs` 复用相同数据，将结果写到 `build/linx-extra`。以下命令检查两组设备结果的通过集。

```sh
python3 tests/cpu/linx_supernpubench/results.py \
    --cpu build/linx-pair/results.json \
    --native build/linx-pair/results.json build/linx-extra/results.json
```

## 结果判读

- `results.json` 记录配置、来源摘要、命令和状态。逐项日志位于 `results/<编号>/<路径>/`。
- `NUMERIC_PASS` 表示数值检查通过。`RUN_OK_UNCHECKED` 仅表示程序正常结束。编译失败、运行失败、超时和精度失败分别记录。
- `--require-native-passes` 要求每个设备通过的配置都在 CPU 通过，数值用例必须通过相应检查。比较工具核对源码摘要、用例定义和输入摘要。缺失记录、空通过集、将数值通过降为仅运行均会报错。检查其余 CPU 失败时查看完整状态表，或单独运行 CPU 路径。
