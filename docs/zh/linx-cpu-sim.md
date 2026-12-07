# Linx PTO-C CPU 仿真

PTO-ISA 在通用 CPU 上执行 Linx Tile 内核。使用支持 C++20 的 GNU 工具链、线程库、公开头文件 `<pto/pto-inst.hpp>` 和命名空间 `pto`。编译时同时定义 `__CPU_SIM` 和 `PTO_CPU_SIM_TARGET_LINX`。指令签名、类型域与布局由 PTO-C 规范定义。[PTO-C](https://linxisa.github.io/PTO-C/)

公开指令范围为 PTO-C `reference/encoding.tsv` 列出的 119 个基础操作，共 239 条重载。序列生成使用 `TCI`，CUBE 加载使用 `TLOAD`，Shared 写回使用 `TSTORE`，Local/Shared 搬运使用 `TMOV`，索引原子访存使用 `MGATHER_*` 与 `MSCATTER_*`。

## 运行一个内核

把下面的程序保存为 `tile.cpp`。它将两个 128 字节的行片段分别加 2，组装为一个 Tile，并检查输出的全部 64 个元素。

```cpp
#include <array>
#include <pto/pto-inst.hpp>

int main()
{
    using namespace pto;
    using Block = Tile<Location::Vec, float, 2, 32>;
    using Row = Tile<Location::Vec, float, 1, 32>;
    std::array<float, 64> input{}, output{};
    input.fill(3.0f);

    global_tensor<const float, RowMajor<2, 32>> src(input.data());
    global_tensor<float, RowMajor<2, 32>> dst(output.data());
    Block x;
    TLOAD(x, src);
    TileReader reader(x);
    TileWriter<Block> writer;
    TADDS(writer.first<Row>(0), reader.read<Row>(0), 2.0f);
    TADDS(writer.last<Row>(1), reader.read<Row>(1), 2.0f);
    auto result = writer.finish();
    TSTORE(dst, result);
    for (float value : output)
        if (value != 5.0f) return 1;
    return 0;
}
```

```sh
g++-15 -std=c++20 -pthread -D__CPU_SIM -DPTO_CPU_SIM_TARGET_LINX -I include tile.cpp -o tile
./tile
```

## 数据与执行

- `global_tensor` 借用调用者的缓冲区。行列、行距和子视图参数以逻辑元素为单位。只读输入使用 `const` 元素类型。
- Reader 借用存活的父 Tile，偏移以 128 字节 CELL 为单位。Writer 通过 `single` 或 `first/middle/last` 描述输出范围，每份描述消费一次，`finish()` 取得组装结果。
- 向量比较生成 `PredicateTile`。`TSEL` 显式接受谓词、真分支和假分支。`reinterpret_tile<T>` 提供等位宽只读视图。
- 在 `pto::linx_cpu::runCore([&] { ... });` 中运行协作内核可启动四个 PE。各 PE 通过 `get_thread_idx()` 取得编号。Shared 结果按指令的参与掩码、覆盖范围及发布阶段提供给消费者。
- 复制 `SharedTile` 会保留当前代的数据。后续生产指令只替换目标对象所持的数据代；旧数据在最后一个持有者和待处理消费者释放后回收。

## 验证

在仓库根目录运行指令回归。第二条命令按基础编码表筛选 PTO-C 公开台账和文档示例，并检查公开定义仅包含基础操作。

```sh
python3 tests/run_cpu.py --testcase linx_native --cxx g++-15 --cc gcc-15
python3 tests/cpu/test_linx_spec.py --spec /path/to/PTO-C --compiler g++-15
```

原生回归包含非法用例编译检查和多翻译单元链接检查。还可启用内存错误与未定义行为检查：

```sh
python3 tests/cpu/test_linx_native.py --compiler g++-15 --sanitize --output-dir /tmp/linx-sanitized
```
