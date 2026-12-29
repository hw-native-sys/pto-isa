# CPU_SIM

CPU_SIM 是一个面向纯 CPU 系统执行的后端实现。

与 NPU 后端相比，CPU_SIM 当前存在以下差异和限制：

- 每个 CPU 工作线程内的 PTO 指令同步执行。对于已支持的同步和通信操作，CPU_SIM 会使用 CPU 同步原语进行模拟，其中包括 TileData `TPUSH`/`TPOP`/`TFREE` FIFO 流程。
- 使用特定的内存模型来模拟 NPU 内存层次（见下文）。
- 多线程支持尚不完整。`Tile` 对象的内存访问不具备线程间同步能力，因此除已支持的通信操作外，不建议跨线程共享 Tile。Tile 的惰性内存分配同样不具备线程间同步能力。

## 启用 CPU_SIM

可通过设置编译宏 `__CPU_SIM` 启用 CPU 后端（CPU_SIM）。启用后，可使用标准面向 CPU 的编译器（如 gcc 或 clang）构建程序。

为兼容原本面向 NPU 的程序，仓库在 `include/pto/common/cpu_stub.hpp` 中为 CPU 平台提供了一些 Ascend 相关函数的替代实现。对于已经使用 NPU 后端的已有程序，包含该头文件后通常只需做少量修改即可在 CPU 上编译。

如果不包含该头文件，则需要自行移除或替换诸如 `aclInit`、`aclrtSetDevice` 等函数调用。

CPU stub 中的 `aclInit`、`aclrtSetDevice` 和 `aclrtCreateStream` 分别用于初始化 CPU_SIM 运行时、保存非负 device ID，以及创建轻量级主机 stream handle。运行时环境变量由 `aclInit` 或首次触发惰性运行时初始化的 API 读取，以先发生者为准。

## CPU_SIM 内存模型

通常情况下，CPU_SIM 中所有 Tile 的内存都分配在系统内存中。这与 NPU 后端不同：在 NPU 后端中，内存会划分为 host memory、device memory，以及设备内部不同的片上存储位置。

为了让 CPU_SIM 的行为更接近 NPU，CPU_SIM 会模拟若干与 NPU 架构对应的独立内存位置。

CPU_SIM 会为每个线程分配以下内存区域：

- `UB`
- `L1`
- `L0A`
- `L0B`
- `L0C`

这些区域本质上是按目标 NPU 架构容量预分配的数组。`TASSIGN` 会从这些数组中为 Tile 绑定某一段内存。例如：

- 若对 `Loc == Mat` 的 Tile 调用 `TASSIGN(tile, 10)`，则该 Tile 会绑定到 `L1[10]` 开始的位置。

### 选择模拟目标架构

A2A3 和 A5 表示要模拟的目标架构，不是宿主机安装的 NPU 型号；CPU_SIM 执行不需要 NPU。
该选择影响内存配置及 `TROWSUM` 等具有架构分支的指令，不代表所有 CPU 指令都已分别实现两种架构的逐位模拟。

模拟器集成可以在编译期固定计算架构：

| CPU 编译标志 | 计算架构和初始内存配置 |
| --- | --- |
| `-D__CPU_SIM -DPTO_CPU_SIM_TARGET_A2A3` | A2A3；192 KiB UB、128 KiB L0C |
| `-D__CPU_SIM -DPTO_CPU_SIM_TARGET_A5` | A5；256 KiB UB、256 KiB L0C |
| 仅 `-D__CPU_SIM`，不指定架构标志 | 下述兼容模式的运行期选择 |

`pto/cpu/target_config.hpp` 按标志是否定义来识别架构。每个 kernel 产物的所有编译单元应使用同一标志。
集成方还应传递 `-include pto/cpu/target_config.hpp`，让不提供该接口的旧版 ISA 在编译时明确报错。
同时定义两个架构标志、缺少 `__CPU_SIM`，或混用 `__NPU_ARCH__` / `PTO_NPU_ARCH_*` 都会报错。
不要用 NPU 架构宏选择 CPU 模拟目标。

固定架构模式在编译期选择具有架构差异的指令路径及能力查询，内存仍按线程延迟分配。
`GetArch()` 在分配前后均报告编译目标；无参数 `Initialize()` 和 `NPU_MEMORY_INIT()` 默认使用该目标。
显式调用 `Initialize`、`SetDefaultArch` 或 `NPU_MEMORY_INIT` 请求其他架构时抛出 `std::invalid_argument`，
定义 `NDEBUG` 也不会关闭此检查。该模式忽略 `PTO_CPU_SIM_ARCH`，但仍支持内存容量覆盖。

固定架构的 Tile、指令入口及内存模型使用与其他架构和兼容模式不同的 C++ 符号。
A2A3、A5 kernel 动态库可以共存于同一进程并复用调用线程；不同架构之间不要传递 C++ Tile 或 pipe 对象，
应以普通指针和标量作为 kernel 接口。修改架构或 ISA 头文件后需要重建预编译产物，并把架构标志纳入缓存标识。
无需在 kernel 入口注入初始化调用。

A5 选择现有 CPU 模拟计算及内存配置，不对应某个具体 A5 芯片型号，也不定义 `PTO_URMA_SUPPORTED`、
引入 NPU 头文件或新增通信引擎；已有 CPU 通信功能保留。模拟容量不是所有 A5 型号的硬件规格。

未定义架构标志时，原有运行期选择仍然可用：

- 无需修改 kernel 或驱动代码：在进程启动前设置 `PTO_CPU_SIM_ARCH=a5`。支持 `a2a3`/`A2A3` 和
  `a5`/`A5`。尚未显式选择默认架构时，未设置或为空的值默认为 A2A3，其他值在首次查询架构或自动初始化模型时
  抛出 `std::invalid_argument`。
- 为后续初始化的线程局部内存模型选择默认架构：在启动阶段、任何线程使用模型之前，调用一次
  `pto::NPUMemoryModel::SetDefaultArch(pto::NPUArch::A5)`。该显式选择的优先级高于 `PTO_CPU_SIM_ARCH`。
- 仅显式初始化当前线程：在绑定或访问 Tile 前调用
  `pto::NPUMemoryModel::Instance().Initialize(pto::NPUArch::A5)`。
- 同时设置默认架构并初始化当前线程：在启动阶段、其他线程使用模型之前，调用一次
  `pto::NPU_MEMORY_INIT(pto::NPUArch::A5)`。该辅助函数同时调用 `SetDefaultArch` 和 `Initialize`，
  但不会重新配置其他线程已初始化的模型。不带参数的 `NPU_MEMORY_INIT()` 会显式将默认架构
  重设为 A2A3，并以 A2A3 初始化当前线程。
- `SetDefaultArch` 不会重新配置已经初始化的线程局部实例。不要在执行期间并发修改默认架构，也不要在 Tile 仍引用模型存储时重新初始化模型。

尚未显式选择默认架构时，各线程在模型初始化前读取环境配置；修改环境变量不会重新配置已初始化的模型。
应在启动工作线程前设置，并在执行期间保持不变。内存分配前调用 `GetArch()` 也遵循此配置，包括将 Tile 直接绑定到主机指针的 kernel。

外部模拟器集成需要在编译期固定架构，或在 kernel 执行前通过兼容接口设置目标；
集成层的 `a5sim` 名称本身不是 pto-isa 内部的架构选择开关。
更多信息请参考 `include/pto/cpu/NPUMemoryModel.hpp` 和 `include/pto/cpu/TAssign.hpp`。

外部 A5 CPU 测试应统一使用目标仓库或安装版本的头文件：

```bash
g++ -std=c++23 -D__CPU_SIM -I/path/to/pto-isa/include kernel.cpp -o kernel
PTO_CPU_SIM_ARCH=a5 ./kernel
```

该 include 路径应排在其他 CANN include 路径之前。架构配置作用于编译可执行文件时使用的头文件，不会更新
已安装的头文件副本。选择 A5 后，模型的 L0C 容量为 256 KiB；A2A3 为 128 KiB。显式容量覆盖仍然生效。

### 内存容量覆盖 <a id="memory-capacity-overrides"></a>

可通过以下环境变量覆盖各模拟内存区域的容量。变量值以字节为单位，必须是 `std::size_t` 可表示的十进制正整数，且不含正负号或空白字符：

- `PTO_CPU_SIM_UB_BYTES`
- `PTO_CPU_SIM_L1_BYTES`
- `PTO_CPU_SIM_L0A_BYTES`
- `PTO_CPU_SIM_L0B_BYTES`
- `PTO_CPU_SIM_L0C_BYTES`

CPU_SIM 默认采用架构对应的 UB 容量：A2A3 为 192 KiB，A5 为 256 KiB。
`PTO_CPU_SIM_UB_BYTES` 可覆盖该容量。应在初始化内存模型前设置这些环境变量。

未设置、空字符串、零、格式错误或超出数值范围时，采用所选架构对应区域的默认容量。
正整数允许包含前导零，例如 `00032768` 表示 32768 字节。

`TASSIGN` 接受模拟内存区域中的字节偏移，也接受调用线程模拟缓冲区或仍有效的已登记主机存储的基址、内部指针所转换的整数地址。
指针形式会在同一存储上创建别名；不支持任意未登记的主机指针。两种形式均按 Tile 的物理存储字节数或 `ConvTile::bufferSize` 检查其是否完全位于所选缓冲区内。
越界分配会输出 `PTO_CPU_ASSERT` 诊断并终止进程；该检查在 Debug 和 Release 构建中均生效，包括定义了 `NDEBUG` 的情况。

## 自动内存分配

定义 `__PTO_AUTO__` 后，CPU_SIM 中的常规 `Tile` 支持惰性后备存储。如果 Tile 尚未通过 `TASSIGN` 绑定内存，则首次调用 `data()` 时会为其分配私有的主机内存。未定义 `__PTO_AUTO__` 时，常规 Tile 必须在指令访问其数据前显式绑定内存，下文所述由 `TPOP` 提供后备存储的目标除外。

后备存储来自主机内存，不对应 Tile 声明的内存位置，也不会与模拟的 UB、L1、L0A、L0B 或 L0C 缓冲区重叠。如果需要模拟内存位置、偏移、别名或通信行为，应使用 `TASSIGN`。不提供惰性后备存储的其他 Tile 抽象仍需显式绑定内存。

为避免 `__PTO_AUTO__` 模式下并发执行首次访问，CPU_SIM 的 `TMATMUL` 实现会在启动并行工作线程前，由调用线程完成输出、可选累加器和两个矩阵输入 Tile 的后备存储初始化。`TMATMUL_MX` 路径还会初始化两个缩放 Tile。

### TPOP 后备存储与 Tile 视图 <a id="tpop-backed-tile-views"></a>

若 TileData 目标的 `data()` 返回空指针，`TPOP` 会分配独立的线程局部主机存储，并将其范围登记到 `NPUMemoryModel`。
该行为适用于切分和不切分流程；已有存储的目标保持原绑定。独立分配的存储不属于 UB、L1 或 L0，也不占用这些区域的配置容量。

可在同一线程中使用 `TASSIGN(view, reinterpret_cast<std::uintptr_t>(tile.data() + offsetElements))` 创建该已登记存储的视图。
偏移以源指针类型的元素为单位。视图与目标共享读写，且视图完整的物理存储范围必须位于分配内。
别名不复制数据，也不延长分配的寿命。主机分配缓存的寿命长于 Tile 对象，并在线程退出时释放；后续 pop 可以复用并覆盖缓存存储。
`TFREE` 释放 FIFO 槽位，不释放目标的后备分配。重置或重新初始化模拟内存区域不会释放这部分独立存储。

常规 `Tile::data()` 在 `__PTO_AUTO__` 下分配的私有惰性存储与 TPOP 分配缓存独立，不会自动登记为整数指针形式 `TASSIGN` 的别名来源。
需要此类别名时，应在使用前将源 Tile 显式绑定到模拟内存区域。

## 使用建议

对于不由 TPOP 管理目标存储的常规 `Tile`，可采用以下两种策略之一：

- **直接内存绑定**：为每个 Tile 显式调用 `TASSIGN` 绑定内存，并手动计算合适的偏移。
- **惰性后备存储**：定义 `__PTO_AUTO__` 后不显式绑定 Tile，由首次 `data()` 调用分配私有主机内存。

直接绑定用于模拟指定的 NPU 内存区域；惰性后备存储适用于 CPU 侧私有 Tile 的正确性验证，不模拟具体片上地址。

## 已支持行为和后端差异

- CPU_SIM 同时实现单目标与双目标 ND→2×NZ `TEXTRACT` 重载（`TEXTRACT_ND2XNZ_IMPL`）。双目标形式按契约校验
  ND 源与 NZ 目标布局、元素类型一致、目标列按 `c0` 对齐、源行步长按 32 字节对齐及 `PTO_CPU_ASSERT` 窗口边界，
  逐元素复制有效窗口（支持 `CompactMode::RowPlusOne` 面板步长），不施加 NPU 的元素类型白名单限制，也不在 A2/A3
  模式下拒绝 `CompactMode::RowPlusOne`。后端约束见 [TEXTRACT](../isa/TEXTRACT.md)。
- `TINSERT` 的 `SPLIT2`/`SPLIT4` 模式按 A5 的完整列块、行补齐和 Compact 步长执行 Vec→Mat 搬运，
  源和目标必须为有效窗口之外的实际搬运区域提供存储空间。类型与布局约束见 [TINSERT](../isa/TINSERT.md)。
- A5 模式下，Vec NZ→NZ `TLOAD` 按 GM 列块数、Tile 有效行数和物理 Stride 搬运；
  有效列之外的源列块也会加载。范围与 Padding 行为见 [TLOAD](../isa/TLOAD.md)。
- A5 模式的普通矩阵乘支持 FP8 E4M3/E5M2 的四种输入组合和 HIF8×HIF8，使用 float 累加器。
  该规则适用于 `TMATMUL`、`TMATMUL_ACC`、`TMATMUL_BIAS` 及对应的 `TGEMV` 入口；
  类型和精度约束见 [TMATMUL](../isa/TMATMUL.md)。这些路径的架构检查在定义 `NDEBUG` 时关闭。
- `hifloat8_t` 编码和解码使用共用查找表，按前缀长度确定指数和尾数字段；例如原始编码 `0x18` 表示 0.5。
- CPU_SIM `TROWSUM` 根据编译期目标选择计算及检查路径；兼容模式使用调用线程已初始化的架构，两种路径均接受但不访问 `tmp`。类型、布局和数值边界见 [TROWSUM](../isa/TROWSUM.md#cpu_sim实现检查)，计算方式见下文 [TROWSUM 实现说明](#trowsum-实现说明)。
- 当各操作数的元素类型及运行时有效形状一致时，CPU_SIM `TADD` 和 `TABS` 支持操作数使用不同的 Tile 类型，包括混用静态和动态 `ValidRow`/`ValidCol` 模板参数。CPU_SIM 按每个操作数自身的 Tile 布局和物理形状计算索引；运行时有效形状不一致会触发断言。
- CPU_SIM 同时实现 `TCI(dst, start)` 和 `TCI(dst, start, tmp)`。三参数形式接受 `tmp` 但不访问其存储，其升序或降序序列语义与两参数形式相同。编写跨后端 kernel 时，仍须保留目标 NPU 后端要求的临时空间分配。
- CPU_SIM 实现了 `TCVT` 带或不带临时 Tile、显式或省略 `SaturationMode` 的全部四种重载。带临时 Tile 的形式接受但不访问 `tmp`，并与对应的不带临时 Tile 形式保持相同转换结果。CPU_SIM 默认使用 `SaturationMode::OFF`；跨后端 kernel 仍须保留 NPU 所需的临时空间。
  FP32 到 FP8 E4M3/E5M2 的转换遵循舍入与饱和模式；`CAST_NONE` 和 FP8 不支持的 `CAST_ODD` 与 A5 一致，
  回退为最近偶数舍入。格式及溢出语义见 [TCVT](../isa/TCVT.md)。
- 使用 `SLayout::NoneBox` 的 `TileType::Vec` Tile 做 `TSTORE` 时，只有一种情形按 Tile 自身布局选择 GM 遍历方式，与硬件 DMA 一致：即在 ND/DN/NZ 同布局之外，`TSTORE` 额外允许的单行或单列配对。ColMajor 的 `[N, 1]` Tile 经 ND `GlobalTensor` 落盘，或 RowMajor 的 `[1, N]` Tile 经 DN `GlobalTensor` 落盘，都按连续向量写入，而不是按另一维的跨距散开。其余组合（包括列数大于 1 的 ColMajor Tile）仍按 `GlobalTensor` 的布局取映射。`TLOAD` 不存在该情形：`TileType::Vec` 加载只接受匹配布局。
- TileData `TPUSH`/`TPOP`/`TFREE` 使用主机侧 `TPipe` FIFO 模型。该模型会等待空闲槽位和就绪数据。对于 `Direction::DIR_BOTH`，C2V 和 V2C 使用独立的环形队列，每个方向各有 `SlotNum` 个槽位及独立的 payload、游标和同步状态。该模型通过模拟的 block/subblock 上下文协调 split lane。即使生成代码传入了非空 NPU GM workspace，TileData 数据也始终保存在主机 FIFO 状态拥有的槽位中，CPU_SIM 不会访问该 workspace。`TFREE` 会参与 CPU FIFO 的释放协议并释放对应方向，不是 A2A3 TileData 路径中的空操作。在 `TileSplitAxis::TILE_NO_SPLIT` 下，TileData `TPUSH` 按实际搬运窗口的形状（即所推送 Tile 的有效形状）排布槽位 payload，因此推送宽 Tile 的窄视图时，行与消费者弹出的 Tile 仍然对齐；split 轴仍使用生产者 Tile 的声明形状。CPU_SIM 当前不支持公共 GlobalData `TALLOC`/`TPUSH`/`TPOP`/`TFREE` 流程。
- CPU_SIM 中，Tile-vs-Tile `TCMPS` 重载逐元素比较 `src0[i,j]` 与 `src1[i,j]`。该行为与 A5 一致，与 A2/A3 的标量广播行为不同；标量重载仍按通常的标量比较语义执行。
- CPU arg-reduce 实现（`TCOLARGMIN`、`TCOLARGMAX`、`TROWARGMIN` 和 `TROWARGMAX`）支持 integral、`half`、`bfloat16_t` 和 `float` 源元素。索引输出必须为 `int32_t` 或 `uint32_t`，临时 Tile 参数在 CPU_SIM 中不使用。
- CPU_SIM 为 `TGATHER`、`TREDUCE`、`TSCATTER` 和 `TBROADCAST` 提供 `CollEngine::AIV` 与 `CollEngine::CCU`
  路径，支持单缓冲和乒乓双缓冲重载。CCU 路径由软件实现，不使用硬件 CKE 门控。
    - `CcuInputSource::HostManaged`：调用方预先填充输入缓冲区，再由根节点调用集合通信指令。
    - `CcuInputSource::AivStored` 下的 `TGATHER` 或 `TREDUCE`：每次操作中，每个 rank 调用一次，将 `ctx.selfIdx`
      设为自身的 rank 索引，并将计算结果从 Tile 写入 `parallelGroup[selfIdx]`。各次调用必须使用相同的 rank 数量和
      根节点索引，并共享同一个 rank 张量描述符数组。可以使用指向该数组的不同 `ParallelGroup` 对象；即使指向相同的
      数据缓冲区，不同的描述符数组也不会被视为同一个数组。最后完成写入的 rank 执行集合操作，将结果写入根节点的
      目标缓冲区，不受 rank 到达顺序的影响。根节点的调用可能在输出就绪前返回。所有调用返回之前，描述符数组和
      输入输出缓冲区必须保持有效；所有调用返回后，才可读取结果或在该数组上再次发起同一种集合操作。
    - `CcuInputSource::AivStored` 下的 `TSCATTER` 或 `TBROADCAST`：根节点通过 `ctx.selfIdx` 标识自身，将计算结果
      从 Tile 写入 `srcGlobalData`，再将数据分发到目标缓冲区。非根节点不发布输入 Tile，无需调用，但其目标缓冲区
      必须已分配且可写。
- `SYNCALL`（包括带 workspace 的 Soft 形式）当前在 CPU_SIM 中只是兼容性空操作，不能作为 CPU 工作线程屏障。工作线程需要交换数据时，必须使用已有 CPU 实现的同步或通信操作。
- 外部 simulator 可通过 `pto::cpu_sim::register_hooks` 提供 subblock ID 和共享 `TPipe` 状态回调。未直接注册回调时，CPU_SIM 还会从主机进程解析 `pto_sim_get_subblock_id` 和 `pto_sim_get_pipe_shared_state` 符号。

### TROWSUM 实现说明

类型、布局和有效区域约束见 [TROWSUM 的 CPU_SIM实现检查](../isa/TROWSUM.md#cpu_sim实现检查)。
以下为 [CPU 实现](../../../include/pto/cpu/TRowSum.hpp) 的计算方式，不是新增的 NPU 接口约束。

- A5 浮点路径使用 `rowSumTreeAcc<TileSrc, float>`，按累加器位宽分组（`256 / sizeof(float)`，`float`
  与 `half` 均为每组 64 lane，与设备 `CCE_VL / sizeof(float)` 分组一致）。组内按相邻元素二叉树归约；尾组未使用的 lane 补零，
  不读取源 Tile 的无效填充区。各组结果从正零开始按列地址递增顺序累加。
  所有部分和均保持在 `float`（fp32），因此 `half` 输入仅在写回时舍入一次（精度提升为 fp32）；
  对 `float` 输入，这些转换是空操作。
- A5 整数路径使用 `rowSumModular`，通过无符号模运算避免有符号溢出的未定义行为。
  `int16_t` 使用 32 位累加器，最终截取低 16 位；其他支持的整数按自身位宽回绕。
  有符号输出保留结果位模式，不执行饱和处理。
- A2A3 保留原 CPU 累加循环，使用 `TypeSum<TileDst>`：
  `half`/`bfloat16_t` 输出先用 `float` 累加，写回时转换；其他输出用自身类型。
  此路径不采用 A5 的归约树或无符号模运算溢出处理。
  行主序循环保留向量化提示：即使未启用 `-ffast-math`，Clang 也可能重排浮点加法。
  因此不保证严格从左到右累加，也不保证不同编译器的结果逐位一致。
- 不支持原生 BF16 的工具链可能将 `bfloat16_t` 定义为 `half` 的别名；
  该占位类型走 half 路径，不代表实现了 BF16 模拟。
- CPU 归约入口及执行函数均以 `uint32_t` 传递有效行、列数，避免 16 位截断；
  这不代表支持任意 32 位大小。Tile 维度及 `Numel` 仍为 `int`，
  布局、元素数可表示范围及可用存储约束仍然适用。
- 固定架构归约不查询可变运行期状态。兼容模式在调用线程初始化内存模型后选择架构专用归约，
  内部行并行工作线程执行该选择，不读取自身线程局部模型的默认架构；
  这不会初始化其他调用线程或模拟核工作线程。
  线程配置见[多核执行](#多核执行)。

A5 实现模拟特定归约顺序，不构成完整的 A5 真机逐位验证；
NaN payload、非正规数/flush-to-zero 等宿主机与设备间差异尚未证明等价。
A2A3 兼容路径也不承诺与真机逐位一致。依赖 A5 归约顺序时，不应启用 `-ffast-math` 等允许浮点重结合的选项。

## 多核执行

模拟核工作线程与单条指令内部的行并行线程不同。例如，`TROWSUM` 使用
`include/pto/cpu/parallel.hpp` 中的编译期控制项，`PTO_CPU_SIM_NUM_CORES` 不控制这组线程。
内部行并行需要至少两行、两个可用线程，且 `rows * cols >= PTO_CPU_PARALLEL_THRESHOLD_ELEMS`
（默认 16384）。`PTO_CPU_MAX_THREADS` 是编译期线程数上限（0 表示使用硬件并发数），
不是运行时环境变量。

`pto::cpu_sim::LaunchKernelMultiCore` 会为每个活跃的模拟核启动一个 CPU 工作线程，并初始化该线程的 block 和 subblock 执行上下文。默认配置的核数为 4，可通过 `PTO_CPU_SIM_NUM_CORES` 调整。应在初始化 CPU_SIM 运行时前设置该环境变量。

启动参数可指定请求核数、总工作项数、工作粒度、每个 block 的 subblock 数量以及显式 block 数量。`get_block_idx()`、`get_subblockid()` 和 `get_subblockdim()` 返回当前 worker 的 launch 上下文，`get_coreid()` 等同于 `get_block_idx()`。`get_block_num()` 返回 `PTO_CPU_SIM_NUM_CORES` 的配置值；当某次 launch 显式限制 block 数或根据工作项缩减活跃 block 时，该值可能大于实际活跃 block 数。

## 指令 Trace

指令 Trace 默认在构建时关闭。运行 CPU ST 时，可通过以下命令启用：

```bash
python3 tests/run_cpu.py --trace-mode
```

该参数会设置 CMake 选项 `PTO_CPU_SIM_TRACE_MODE`。启用 Trace 的构建会记录指令操作码、block 索引、subblock ID、指令序号、Tile 操作数和标量操作数。每次启动内，按 `(block_idx, subblock_id)` 区分执行线程，按 `sequence_id` 确定该线程的指令顺序。启用采集且 `KernelLaunchOptions::write_trace_files` 为 `true`（默认值）时，`LaunchKernelMultiCore` 会将合并后的 JSON Lines Trace 写入：

```text
cpu_sim_traces/<kernel_name>/launch_<id>/trace.jsonl
```

以下环境变量用于控制运行时 Trace：

- `PTO_CPU_SIM_TRACE_ENABLE`：提供运行时初始化时的默认采集设置。设置为 `0` 或 `false` 可关闭 Trace，显式 API 设置优先于该默认值。
- `PTO_CPU_SIM_TRACE_DIR`：覆盖默认的 `cpu_sim_traces` 输出目录。

应在初始化 CPU_SIM 运行时前设置这些环境变量。也可使用 `include/pto/cpu/trace.hpp` 中的接口重置、查看、复制或序列化当前线程的指令记录。

使用 `python3 tests/run_cpu.py --testcase ttrace --trace-mode` 运行 Trace 专项回归，检查指令操作数、环境默认值、初始化前后的显式开关，以及包含多个 block 和 subblock 的重复启动与独立文件导出。不传 `--trace-mode` 时，同一测试集也会验证编译关闭 Trace 后的计算行为。

以下独立 CPU 示例不依赖 CANN 运行时：

```bash
cmake -S kernels/custom/fused_add_relu_mul -B build/fused_trace \
  -DPTO_CPU_SIM_STANDALONE=ON -DPTO_CPU_SIM_TRACE_MODE=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/fused_trace --parallel 2
PTO_CPU_SIM_NUM_CORES=4 PTO_CPU_SIM_TRACE_ENABLE=1 PTO_CPU_SIM_TRACE_DIR=build/fused_trace/traces \
  build/fused_trace/fused_add_relu_mul_cpu_sim --functional-only
```

该命令验证基础、双缓冲和大 Tile kernel，覆盖不足一个 Tile 的尾块，并跳过性能基准。每次启动分别生成一个 `trace.jsonl` 文件。
回归验证应运行该功能示例，以及分别编译开启和关闭 Trace 的 `ttrace` 回归。示例检查数值结果，`ttrace` 检查指令记录和文件导出。

外部运行时若直接调用 kernel，必须在编译时设置 `PTO_CPU_SIM_TRACE_MODE=1`，并在执行 kernel 的线程上管理 `ResetInstructionTrace()` / `DumpInstructionTraceJson()`。直接调用 kernel 不会经过 `LaunchKernelMultiCore`，也不会自动导出 Trace。

`SetInstructionTraceEnabled(bool)` 控制已启用 Trace 构建中的采集，并在 `write_trace_files` 开启时控制自动导出；`IsInstructionTraceEnabled()` 返回当前开关状态。显式 API 设置优先于环境默认值，即使在首次启动前设置，也不会被运行时初始化覆盖。该开关作用于整个进程，应在启动前或两次启动之间设置；编译关闭 Trace 时无法通过该 API 开启。编译期常量 `kInstructionTraceEnabled` 表示构建是否包含 Trace 能力。

直接调用 kernel 时，环境默认值需要外部运行时初始化 CPU_SIM 运行时后才会生效，也可以直接调用 `SetInstructionTraceEnabled(bool)` 显式控制采集。
