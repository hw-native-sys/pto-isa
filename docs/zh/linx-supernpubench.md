# 在 Linx CPU 仿真器上验证 SuperNPUBench

在 pto-isa 根目录运行下列命令。将 `BENCH` 指向干净的 [SuperNPUBench 检出目录](https://github.com/PTO-ISA/SuperNPUBench/tree/af13a329e114bccc72548983ebcb64d934dc267e)。需要支持 `_Float16` 和 `__bf16` 的 C++20 或更新编译器、GNU Make、objcopy、Python 3、NumPy 及基准参考脚本的依赖。以下示例使用 GCC 15。每次运行指定新的输出目录。

CPU 路径需要支持 `linx_cpu::runSmt0` 和 `runBlock` 的[执行模型](https://gitcode.com/cann/pto-isa/pull/2429)。如果当前仓库没有 `include/pto/cpu/linx/block_runtime.hpp`，将 `PTO_ISA_ROOT` 指向含有上述接口的 pto-isa 检出目录，或指定 `--pto-isa /path/to/checkout`。单独运行原生路径可以省去这一步。

## 运行 CPU 示例

```sh
python3 tests/cpu/test_linx_supernpubench.py \
  --benchmark "$BENCH" --compiler g++-15 --routes cpu \
  --ids C0001,S0014,N0008,Q0028 --output-dir /tmp/linx-cpu-examples
```

适配器将上游源码复制到隔离目录，改写其中的设备接口和启动逻辑，保留上游参考输出与容差。输出目录中的 `host-adapter.patch` 记录全部源码改动。

| 套件 | 上述版本的覆盖范围 |
| --- | --- |
| `--suite one-level`（默认） | `cases.json` 中的 642 个配置，含 R0001–R0030 的 30 个 Algorithm D 和 D2 变体 |
| `--suite micro` | `microbenchmark/coverage.json` 的 454 个 active 项，使用 `res_check=on` |
| `--suite qli` | 独立 QLI 的三组 (tokens, k, seed)，分别为 (128, 8, 41021)、(257, 17, 41021)、(640, 512, 41022) |

省略 `--ids` 即运行整个套件。可用 `--jobs` 控制并行度，用 `--timeout 600` 调整大型用例的超时，用 `--input-dir /path/to/previous/inputs` 复用 one-level 的输入与参考结果。

## 与 gfrun 对照

将 `TILEOP` 指向原生 TileOp API，`SDK` 指向包含 `bin/clang` 的 Linx 工具链，`MODEL` 指向包含 `bin/gfrun` 的模型目录。hosted 入口使用四个原生线程。独立 QLI 自带启动代码，可省略 `--upstream`。

```sh
python3 tests/cpu/test_linx_supernpubench.py \
  --benchmark "$BENCH" --compiler g++-15 --routes cpu,upstream \
  --upstream "$TILEOP" --toolchain "$SDK" --model "$MODEL" \
  --require-native-passes --ids C0001,C0099,Q0018,S0014 \
  --timeout 600 --output-dir /tmp/linx-paired
```

默认要求所有指定的 CPU 用例通过，包括原生编译期拒绝的配置。加上 `--require-native-passes` 后同时运行两条路径，要求原生通过的每一项在 CPU 上通过。记录缺失、数值输入不一致或原生通过集为空也会报错。使用独立 worker ABI 时，提供 `--worker-entry` 指定匹配的启动汇编，并根据需要设置 `--musl-libs`。

多个 SDK 可共用一次 CPU 结果。用相同的基准源码和冻结输入，针对各 SDK 分别执行 `--routes upstream`，随后按套件比较。CPU 报告必须包含所有待核对的 ID，原生报告可分批生成，合并后必须覆盖 CPU 清单。任一路径通过即纳入原生通过集。任一路径通过数值校验，则 CPU 也必须通过数值校验并匹配输入。

```sh
python3 tests/cpu/linx_supernpubench/results.py \
  --cpu /tmp/linx-cpu/results.json \
  --native /tmp/linx-hosted/results.json /tmp/linx-worker/results.json
```

`results.json` 保存各项状态、启动模式、输入摘要、命令和日志路径。`provenance.json` 记录源码及编译器信息。`NUMERIC_PASS` 表示通过内置检查或参考输出比对。`RUN_OK_UNCHECKED` 仅代表运行成功，包含 GMOV 和 TPREFETCH 微基准。单线程 GMOV 使用本地搬运，1×1 恒等 TIMG2COL 使用相应行片段的加载，两项均未执行原汇编指令。

## CPU 启动方式

| 记录值 | 线程与数据分配 |
| --- | --- |
| `smt0` | `runSmt0` 单线程全宽执行。四 Bank 列规约通过私有 STREG 紧凑回搬部分结果后再规约。 |
| `lxt1-4` | `runBlock(0x1e, ...)` 把物理槽 1–4 映射为逻辑序号 0–3。矩阵乘和注意力内核沿 M 维分片，调整缩放参数偏移，各槽持有独立右矩阵。 |
| `block` | `runBlock(0x0f, ...)` 保留逻辑序号 0–3，使用 `linx_cpu::syncCore()` 同步所有参与者。 |
| `core4` | `runCore` 保留旧四 PE 的协作共享与寄存器布局，单独统计。 |

启动方式在编译前确定。依赖旧共享操作数或按 PE 分片的卷积、复用 A 的矩阵乘、部分低精度注意力、QLI、归一化、量化、gather、view-copy 和 MoE 仍使用四 PE 路径。运行器不会在 Block 失败后切换到兼容路径重试。

无需检出 SuperNPUBench 即可用 `python3 tests/cpu/test_linx_runners.py -v` 检查适配规则、桥接代码与验收判据。
