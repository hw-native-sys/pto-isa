# TPUSH

## 标量控制 FIFO

A5 NPU 的 `TPipe` 控制通路支持 V2C 的 OR/AND 谓词归约与 C2V 标量广播。
`CtrlPipeConfig` 可选择参与的 AIV，并独立启用或禁用前向和反向依赖。
共享的 A6 后端仅支持 AIV0。控制 FIFO 按消息释放槽位，不使用数据 FIFO 的批量释放规则。
控制通路的模板参数、存储布局及生命周期约定见
[标量控制 FIFO](../../../tests/npu/a5/src/st/testcase/tpushpop_ctrl/README_en.md)；下文的数据 Tile 约束仍适用于数据 FIFO。

## 产品支持情况<a name="section73648168211"></a>

<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3系列产品：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2系列产品：支持
<!-- end id3 -->

## 指令示意图

![TPUSH tile operation](../../figures/isa/TPUSH.svg)

## 简介

将生产者tile推入FIFO中，用于Cube-Vector之间的数据传输和核间同步。

本指令支持显式指定 `TileSplitAxis`、显式指定subblock ID、参数反转且不指定 `Split` 的TileData重载，以及 `GlobalData` 和 `TConfig` 重载。

在 A5、A6 和 A6R2 NPU 上，`TPUSH` 还可[提交由 `TALLOC` 预留的本地槽位](#本地槽位提交)。

## 操作语义

对于TileData流程：

1. `TPUSH(Pipe&, TileData&, Split)` 将生产者tile存入当前FIFO槽位，并为消费者记录数据就绪同步。生产者tile索引在槽位地址计算完成后递增。
2. `TPOP(Pipe&, TileData&, Split)` 等待生产者的数据就绪同步，将当前FIFO槽位加载到消费者tile中。消费者tile索引在槽位地址计算完成后递增。
3. `TFREE(Pipe&, Split)` 释放FIFO中的槽位空间。Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品平台上此接口为空操作（`TPOP` 已在内部执行空闲空间通知），Ascend 950PR/Ascend 950DT平台上会释放 `TPOP` 使用的FIFO槽位空间。

对于GlobalData流程：

1. `TALLOC(Pipe&, GlobalData&)` 从 `TPipe` 中分配一个生产者FIFO槽位，并将其暴露为 `GlobalTensor` 视图。生产者可通过 `TSTORE` 等指令向该槽位写入数据。
2. `TPUSH(Pipe&, GlobalData&)` 为已经由 `TALLOC` 分配的槽位记录数据就绪同步，将FIFO槽位提交给消费者。它本身不会存储tile数据。
3. `TPOP(Pipe&, GlobalData&)` 等待数据就绪，将 `gmTensor` 赋值为当前FIFO槽位地址，并递增消费者tile索引。它不会将数据加载到本地tile，也不会释放槽位。消费者可通过 `TLOAD` 等指令从槽位中读取数据。
4. `TFREE(Pipe&, GlobalData&)` 释放由 `TPOP(Pipe&, GlobalData&)` 返回的FIFO槽位视图，通知生产者该槽位空间已空闲。

对于 `TConfig` 重载 `TPUSH<Pipe, TileProd, TConfig>(pipe, tile)`，`TConfig` 模板参数用于配置fixpipe转换和布局。NPU后端将其应用于L0C->GM/UB路径，CPU_SIM则将转换结果写入主机FIFO槽位。

### 本地 C2V 累加器的 unit flag

在 A5、A6 和 A6R2 上，普通的 `TPUSH<Pipe, AccTile, Split>` 在 `DIR_C2V` 或 `DIR_BOTH` 的本地 C2V 路径中预留 UB 槽位，通过 FIXP 写入数据，并发出数据就绪信号。

搬出默认使用 `STPhase::Unspecified`。设置 `EN_UNIT_FLAG = true` 后，搬出使用 `STPhase::Final`。仅当每次推送都是相应 L0C 单元的最后一次搬出，且覆盖的单元与生产者通过 `AccPhase::Final` 标记就绪的单元完全一致时，才可启用该选项。最后一次搬出释放这些 L0C 单元。消费者在最后一次读取后调用 `TFREE` 释放 UB 槽位。累加和存储阶段见 [TMOV](TMOV.md)。

- `TILE_NO_SPLIT` 使用 `SingleModeVec0` 将累加器数据搬至 AIV0。在 A5 上，设置 `IsNoSplit = true`。A6 和 A6R2 仅支持 `TILE_NO_SPLIT`。
- 在 A5 上，`TILE_UP_DOWN` 通过一次 `DualModeSplitM` 搬运分别写入两个 AIV，并向两者发出就绪信号。设置 `IsNoSplit = false`。启用 unit flag 时，累加器的行数必须为偶数，其有效行数须在编译时等于总行数（`AccTile::ValidRow == AccTile::Rows`），元素须为 32 位。有效列数可在运行时设置。
- 启用 `EN_UNIT_FLAG = true` 时，此路径在编译时拒绝 `TILE_LEFT_RIGHT`。

使用 `TConfig` 重载时，由 `TConfig::Phase` 指定阶段。使用预留的本地槽位时，在写入槽位的 FIXP 指令上指定阶段。CPU_SIM 模拟 FIFO 搬运，不模拟硬件 unit flag。

### 本地槽位提交

本地槽位提交仅支持手动模式。`TPUSH<Pipe, SlotTile, Split>(pipe, slot)` 用于发布 `DIR_C2V` 的 `Vec` 槽位，或 `DIR_V2C` 的 `Mat` 槽位。通过 `PIPE_FIX`（C2V）或 `PIPE_MTE3`（V2C）发出写入操作后，将 `TALLOC` 绑定的视图传给 `TPUSH`。与 GM 槽位提交一样，此调用即使在设置 `setRecordStatus(false)` 后也会发出数据就绪信号，且不会复制数据或再次递增索引。参见 [TALLOC](TALLOC.md)。

按 FIFO 顺序将每次分配恰好提交一次。C2V 切分模式下，Cube 在发出写入所有参与 AIV 的操作后提交一次。V2C 切分模式下，每个参与的 AIV 写入并提交各自的部分一次。不切分时，向量侧仅 AIV0 参与。

消费者侧的 `TPOP` 和 `TFREE` 在 C2V 方向使用 `PIPE_V` 同步，在 V2C 方向使用 `PIPE_MTE1` 同步。若由其他流水线读取槽位，需在读取前后分别同步。例如，C2V 消费者直接对 UB 视图调用 `TSTORE` 时，需在 `TPOP` 后执行 `PIPE_V → PIPE_MTE3` 同步，并在 `TFREE` 前执行 `PIPE_MTE3 → PIPE_V` 同步。

### A6R2 MaxTrack（C2V Acc→UB）

在 A6R2 上，当 `TConfig` 嵌入的 `MaxTrack` 满足 `groupmax_en=true` 时，同一 `TPUSH<Pipe, TileProd, TConfig>` 重载还会把 MaxTrack 旁路结果写入 C2V UB FIFO：

1. 使用带 MaxTrack 的 `TPipe` 构造函数，在常规 C2V 消费者缓冲之外绑定 `C2V_GROUPMAX_BUF` / `C2V_ROWMAX_BUF`。
2. `TPUSH<Pipe, AccTile, FixpipeParams<..., MaxTrack<...>>>` 执行 Acc→UB fixpipe（`TMovCcToUb`），配置 `set_fixp_max_cfg`，并写入：
   - 主结果到 `C2V_CONSUMER_BUF`（与既有路径相同），
   - 当 `groupmax_en` 时写入 GroupMax 到 `C2V_GROUPMAX_BUF`，
   - 当 `groupmax_en && rowmax_en` 时写入 RowMax 到 `C2V_ROWMAX_BUF`。
3. 消费者侧使用 A6R2 MaxTrack `TPOP` 重载（`vec`+`gMax`，或 `vec`+`gMax`+`rMax`），再调用 `TFREE`。

当 `groupmax_en=false` 时，行为与既有 A5/A6 C2V Acc→UB 路径一致（仅 vec）。实现位于 `include/pto/npu/a6r2/TPush.hpp`。

## C++内建接口

声明位置：`include/pto/common/pto_instr.hpp`：

```cpp
template <typename Pipe, typename TileProd, TileSplitAxis Split,
          std::enable_if_t<is_tile_data_v<TileProd>, int> = 0, typename... WaitEvents>
PTO_INST RecordEvent TPUSH(Pipe &pipe, TileProd &tile, WaitEvents &... events);

template <typename Pipe, typename TileProd, TileSplitAxis Split, typename... WaitEvents>
PTO_INST RecordEvent TPUSH(Pipe &pipe, TileProd &tile, int32_t subBlockId,
                           WaitEvents &... events);

template <typename TileData, typename Pipe, typename... WaitEvents>
PTO_INST RecordEvent TPUSH(TileData &tile, Pipe &pipe, WaitEvents &... events);

template <typename Pipe, typename GlobalData, TileSplitAxis Split,
          std::enable_if_t<is_global_data_v<GlobalData>, int> = 0, typename... WaitEvents>
PTO_INST RecordEvent TPUSH(Pipe &pipe, GlobalData &gmTensor, WaitEvents &... events);

template <typename Pipe, typename TileProd, typename TConfig, typename... WaitEvents>
PTO_INST RecordEvent TPUSH(Pipe &pipe, TileProd &tile, WaitEvents &... events);
```

`Pipe` 通常是 `TPush.hpp` 中声明的  `TPipe`类型：

```cpp
template <uint8_t FlagID, uint8_t DirType, uint32_t SlotSize, uint32_t SlotNum,
          uint32_t LocalSlotNum = 2, bool IsNoSplit = false, bool EN_UNIT_FLAG = false>
struct TPipe;
```

## 数据 FIFO 的释放信用

在 A5、A6 和 A6R2 上，`TPipe` 的完整声明在 `CtrlConfig` 后包含参数 `SyncPeriod_`。

```cpp
template <uint8_t FlagID, uint8_t DirType, uint32_t SlotSize, uint32_t SlotNum,
          uint32_t LocalSlotNum = 2, bool IsNoSplit = false, bool EN_UNIT_FLAG = false,
          typename CtrlConfig = CtrlPipeConfig<CtrlMergeMode::OR,
              IsNoSplit ? VecCubeRatio::V1C1_VEC0 : VecCubeRatio::V2C1_VECS>,
          uint32_t SyncPeriod_ = 0>
struct TPipe;
```

`SyncPeriod_` 指定每个释放信用对应的已消费槽位数。`0` 选择默认值。深度为 1 或 2 时，默认周期为 `SlotNum`，深度更大时为 `SlotNum / 2`。显式周期范围为 `1` 到 `SlotNum`。周期为 `1` 时，每释放一个槽位就发出一个信用。

采用默认同步设置时，前 `SlotNum` 次分配使用空槽位。生产者首次回绕到槽位 0 时等待释放信用，之后每组 `Pipe::SyncPeriod` 个槽位等待一次。生产者析构时仅等待完整分组中尚未收回的信用。空管道无需等待。例如，深度为 2 的管道处理三个槽位，周期为 2 时析构无需等待，周期为 1 时析构等待两个信用。

最后一组不足一个周期时不发出信用。新管道复用这些槽位的存储空间或同步标志前，须与消费者同步，确保消费者已读完这些槽位。

控制 FIFO 仅允许将 `SyncPeriod_` 设为 `0` 或 `1`，两种设置均按消息释放信用。

## 约束

[本地槽位提交](#本地槽位提交)时，C2V 使用 `Vec` 视图，V2C 使用 `Mat` 视图。下列 TileData 生产者约束适用于由 `TPUSH` 搬运数据的情况。

- **TileData类型生产者**：
    - `TileProd::Loc` 必须是 `TileType::Acc`、`TileType::Vec` 或 `TileType::Ctrl`。
    - `Direction::DIR_C2V`：Cube生产accumulator tile，供vector消费。
    - `Direction::DIR_V2C`：Vector生产vector tile，供cube消费。
    - `Direction::DIR_BOTH`：同一个pipe类型同时支持C2V和V2C生产者。
- **FIFO槽位**：
    - `SlotSize` 必须足够容纳一个逻辑FIFO条目。
    - `SlotNum >= 1`。
- **Ascend 950PR/Ascend 950DT同步标志**：
    - `FlagID + 1` 不得超过 `MAX_SYC_ID`。
    - `DIR_BOTH` 和 `DIR_BOTH_GM` 会使用到 `FlagID + 3`；同时使用两个方向时，`FlagID + 3` 不得超过 `MAX_SYC_ID`。
- **Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品切分行为**：
    - `TileSplitAxis::TILE_NO_SPLIT`：不做切分。在Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品上要使能此切分模式，需要AIV0,AIV1陪跑同步操作。
    - `TileSplitAxis::TILE_UP_DOWN`：向量子块映射到上下两个行半区。
    - `TileSplitAxis::TILE_LEFT_RIGHT`：向量子块映射到左右两个列半区。
- **Ascend 950PR/Ascend 950DT切分行为**：
    - `TileSplitAxis::TILE_NO_SPLIT`：不做切分。
    - `TileSplitAxis::TILE_UP_DOWN`：将数据按照上下切分。当Cube->Vector方向且L0C->UB通路时，该切分模式仅支持数据类型为b32，且srcTile的validRows必须为2的整数倍。当Vector->Cube方向且UB->L1通路时，vector子块会分别插入上、下两个行区域。
    - `TileSplitAxis::TILE_LEFT_RIGHT`：将数据按照左右切分成两个列半区。当Cube->Vector方向且L0C->UB通路时，该切分模式仅支持数据类型为b32，且srcTile的validCols必须为32的整数倍。当Vector->Cube方向且UB->L1通路时，该切分模式下validCols必须是32字节的整数倍。
    - `TileSplitAxis::TILE_UP_DOWN_ODD` / `TileSplitAxis::TILE_LEFT_RIGHT_ODD`：当Cube->Vector方向且L0C->UB通路时，或当Vector->Cube方向且UB->L1通路时，不支持该切分模式，`TPUSH` 在编译期报错。
- **A6切分行为**：
    - 仅支持 `TileSplitAxis::TILE_NO_SPLIT`，因为 A6 硬件只支持一个 AIC 与一个 AIV 通信。
- **简化版TileData接口**：
    - `TPUSH(TileData&, Pipe&)` 内部使用 `TileSplitAxis::TILE_NO_SPLIT` 语义。
    - `TileData::Loc` 必须为 `TileType::Acc` 或 `TileType::Vec`。
- **TConfig接口**：
    - `TConfig` 是决定推送行为的配置类型（实现定义）。
    - `TileProd::Loc` 必须为 `TileType::Acc`、`TileType::Vec` 或 `TileType::Ctrl`。
- **A6R2 MaxTrack（`groupmax_en=true`）**：
    - 仅支持 A6R2 的 C2V UB FIFO（`Pipe::is_c2v_ub` 或 `Pipe::is_both`）。
    - 使用 `TPipe(gm, C2V_CONSUMER_BUF, V2C_CONSUMER_BUF, C2V_GROUPMAX_BUF, C2V_ROWMAX_BUF)` 构造管道。
    - `groupmax_en` / `rowmax_en` 仅在 `LayoutMode` 为 `NZ2ND` 或 `NZ2DN` 时生效。
    - 经 `FixpipeConsDType` 后的结果类型必须是 `float`、`half` 或 `bfloat16_t`。
    - `TileProd::Cols` 必须能被 `group_num` 整除；GroupMax 每行字节数必须 32B 对齐。
    - 当 `rowmax_en=1`，或当 `groupmax_en=1` 且为 `NZ2DN` 时：`srcTile` 的 `validRow` 必须 `<= 128`。
    - 当 `groupmax_en=1` 且为 `NZ2ND` 时：`N / group_num` 必须 `<= 16`。
    - `groupmax_en=true, rowmax_en=false` → 输出 vec + gMax；`groupmax_en=true, rowmax_en=true` → 输出 vec + gMax + rMax。
    - MaxTrack 推送内部使用 `TILE_NO_SPLIT` 的 allocate/record。
    - 写入 `set_fixp_max_cfg` 的 GroupMax / RowMax UB 地址以 C0（32B）为单位。
- **NPU同步**：
    - 空闲空间等待是稀疏的，并由 `Pipe::SyncPeriod` 控制。
    - 每次 `TPUSH` 都会发出数据就绪记录。
- **GlobalData类型生产者**：
    - `gmTensor` 必须是由 `TALLOC` 返回的FIFO槽位视图。
    - 调用 `TPUSH(Pipe&, GlobalData&)` 之前，数据必须已经写入 `gmTensor`。
    - `TPUSH(Pipe&, GlobalData&)` 忽略tensor内容，只将FIFO槽位提交给消费者。
- **CPU_SIM FIFO模型**：
    - FIFO状态由主机线程共享。`TPUSH` 通过互斥锁和条件变量等待空闲槽位并提交数据。
    - TileData 数据使用主机 FIFO 状态拥有的存储；即使构造 `TPipe` 时传入了非空 NPU GM workspace，CPU_SIM TileData 流程也不会访问该 workspace，从而使数据生命周期与槽位状态受同一套同步保护。
    - TileData生产者支持 `DIR_C2V`、`DIR_V2C` 和 `DIR_BOTH`。`DIR_BOTH` 管道为 C2V 和 V2C 分别维护独立的环形队列，每个方向各有 `SlotNum` 个槽位，以及独立的数据存储、游标和同步状态。一个方向占满不会占用另一方向的容量；提交序号用于保持各方向内部的 FIFO 顺序。
    - CPU_SIM 会等待由对应方向生产者游标选中的具体槽位变为空闲，不模拟 NPU 的 `SyncPeriod` credit 节奏。
    - 切分模式根据当前subblock上下文选择lane。`TILE_NO_SPLIT` 使用一个生产者lane。对于启用 `IsNoSplit` 的C2V管道，一个生产者槽位可根据运行时subblock数量协调一个或两个vector消费者subblock。
    - CPU_SIM 当前未实现显式传入 `int32_t subBlockId` 的重载；应通过模拟subblock执行上下文选择split lane。
    - 简化版接口使用 `TILE_NO_SPLIT`；`TConfig` 接口同样支持CPU fixpipe路径。
    - 在 `TILE_NO_SPLIT` 下，槽位 payload 按实际搬运窗口的形状（即所推送 Tile 的有效形状）排布，因此推送宽 Tile 的窄视图时，行与消费者弹出的 Tile 保持对齐；split 轴则按生产者 Tile 的声明形状排布 payload。
    - CPU_SIM 当前不支持 GlobalData 重载。
- **Tile类型支持**：
    - **TPUSH/TPOP支持的Tile类型**：
        - `TileType::Acc`（累加器Tile）：Cube核心使用，用于C2V方向通信。
        - `TileType::Vec`（向量Tile）：Vector核心使用，用于V2C方向通信。
        - `TileType::Ctrl`（控制Tile）：Vector核心使用，用于V2C_CTRL方向的控制信号通信。

## 定义TConfig

`TPUSH<Pipe, TileProd, TConfig>(pipe, tile)` 重载中的 `TConfig` 模板参数是一个配置结构体，用于控制推送过程中的fixpipe行为。PTO提供了 `FixpipeParams` 结构体来实现此功能。

声明于 `include/pto/common/fixpipe.hpp`：

```cpp
template <bool absEn = false, bool groupmaxEn = false, bool rowmaxEn = false,
          bool rowmaxCompareEn = false, bool rowmaxOutput = false, uint8_t groupNum = 8>
struct MaxTrack {
    static constexpr bool abs_en = absEn;
    static constexpr bool groupmax_en = groupmaxEn;
    static constexpr bool rowmax_en = rowmaxEn;
    static constexpr bool rowmax_compare_en = rowmaxCompareEn;
    static constexpr bool rowmax_output = rowmaxOutput;
    static constexpr uint8_t group_num = groupNum;
};

template <LayoutMode_t layoutMode = LayoutMode_t::NZ2ND,
          QuantMode_t quantMode = QuantMode_t::NoQuant,
          ReluPreMode reluMode = ReluPreMode::NoRelu,
          STPhase phase = STPhase::Unspecified,
          uint8_t subBlockId = 0,
          AtomicType atomicT = AtomicType::AtomicNone,
          ClipReluMode_t clipReluMode = ClipReluMode_t::NOCLIP_RELU,
          bool isChannelSplit = false,
          typename MaxTrackCfg = MaxTrack<>>
struct FixpipeParams {
    static constexpr LayoutMode_t LayoutMode = layoutMode;
    static constexpr QuantMode_t QuantPre = quantMode;
    static constexpr ReluPreMode ReluMode = reluMode;
    static constexpr STPhase Phase = phase;
    static constexpr uint8_t SubBlockId = subBlockId;
    static constexpr AtomicType AtomicT = atomicT;
    static constexpr ClipReluMode_t ClipReluMode = clipReluMode;
    static constexpr bool IsChannelSplit = isChannelSplit;
    using MaxTrackT = MaxTrackCfg;
    static constexpr bool abs_en = MaxTrackCfg::abs_en;
    static constexpr bool groupmax_en = MaxTrackCfg::groupmax_en;
    static constexpr bool rowmax_en = MaxTrackCfg::rowmax_en;
    static constexpr bool rowmax_compare_en = MaxTrackCfg::rowmax_compare_en;
    static constexpr bool rowmax_output = MaxTrackCfg::rowmax_output;
    static constexpr uint8_t group_num = MaxTrackCfg::group_num;
};
```

### TConfig字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| `LayoutMode` | `LayoutMode_t` | 输出数据布局：`NZ2NZ`（NZ→NZ）、`NZ2ND`（NZ→行主序）、`NZ2DN`（NZ→列主序）。默认值：`NZ2ND`。 |
| `QuantPre` | `QuantMode_t` | 量化/反量化模式（由CANN定义）。控制fixpipe推送过程中的数据类型转换。默认值：`NoQuant`。 |
| `ReluMode` | `ReluPreMode` | ReLU激活模式：`NoRelu` 或 `NormalRelu`。默认值：`NoRelu`。 |
| `Phase` | `STPhase` | 存储阶段（用于unit-flag路径）：`Unspecified`、`Partial` 或 `Final`。默认值：`Unspecified`。 |
| `SubBlockId` | `uint8_t` | 子块标识符，用于累加器到向量搬运模式映射（仅Ascend 950PR/Ascend 950DT）。默认值：`0`。 |
| `AtomicT` | `AtomicType` | GM写入的原子操作类型：`AtomicNone` 或 `AtomicAdd`。默认值：`AtomicNone`。 |
| `ClipReluMode` | `ClipReluMode_t` | Clip ReLU模式：`NOCLIP_RELU` 或 `CLIP_RELU`。默认值：`NOCLIP_RELU`。 |
| `IsChannelSplit` | `bool` | 是否启用通道切分。默认值：`false`。 |
| `MaxTrackCfg` | `typename` | A6R2 MaxTrack 旁路配置（`MaxTrack<...>`）。默认值：`MaxTrack<>`（关闭）。 |

### MaxTrack字段说明（A6R2）

| 字段 | 类型 | 说明 |
|------|------|------|
| `abs_en` | `bool` | 求最大前是否取绝对值。默认值：`false`。 |
| `groupmax_en` | `bool` | 是否输出 GroupMax 旁路。NZ2ND 形状为 `[srcValidRow, srcValidCol/group_num]`；NZ2DN 转置为 `[srcValidCol/group_num, srcValidRow]`。开启后走 MaxTrack C2V 路径。默认值：`false`。 |
| `rowmax_en` | `bool` | 是否输出 RowMax 旁路（一维，validCol = 源 validRow）。依赖 `groupmax_en`。默认值：`false`。 |
| `rowmax_compare_en` | `bool` | `set_fixp_max_cfg` 的 rowmax compare 使能。默认值：`false`。 |
| `rowmax_output` | `bool` | `set_fixp_max_cfg` 的 rowmax output 使能。默认值：`false`。 |
| `group_num` | `uint8_t` | 每个 GroupMax 组的元素数。默认值：`8`。 |

MaxTrack push 内部根据 `TileProd` / `TConfig` 推导消费者 Tile 形状：

- Fixpipe vec tile：NZ2ND 为 RowMajor / NZ2DN 为 ColMajor / 否则为 NZ（尺寸与 Acc 相同）。
- GroupMax（RowMajor，ValidRow/ValidCol 为 `DYNAMIC`）：NZ2ND 为 `[srcValidRow, srcValidCol/group_num]`；NZ2DN 转置为 `[srcValidCol/group_num, srcValidRow]`。
- RowMax：`[1, ceil32B(ProdM)]`，RowMajor，`ValidCol=DYNAMIC`（构造或由 TPOP 按 `srcValidRow` 设置）。

### TConfig使用示例

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

template <typename T>
AICORE void example_tconfig_push(__gm__ void *fifoMem)
{
    constexpr uint32_t M = 128;
    constexpr uint32_t N = 128;
    constexpr uint32_t FlagID = 0;
    constexpr uint32_t FifoDepth = 2;

    using Pipe = TPipe<FlagID, Direction::DIR_C2V, M * N * sizeof(T), FifoDepth>;
    using AccTile = TileAcc<float, M, N, M, N>;

    // 定义 TConfig：NZ→行主序布局，反量化到 half，启用 ReLU
    using MyConfig = FixpipeParams<LayoutMode_t::NZ2ND, QuantMode_t::DEQF16, ReluPreMode::NormalRelu>;

    Pipe pipe(fifoMem, 0x0, 0x0);
    AccTile acc;
    TASSIGN(acc, 0x0);

    TPUSH<Pipe, AccTile, MyConfig>(pipe, acc);
}
```

### A6R2 MaxTrack C2V 推送

```cpp
#include <pto/pto-inst.hpp>
#include <pto/common/fixpipe.hpp>

using namespace pto;

AICORE void example_a6r2_maxtrack_push()
{
    constexpr uint32_t M = 128;
    constexpr uint32_t N = 128;
    constexpr uint8_t kGroupNum = 8;
    constexpr uint16_t FLAG_ID = 0;
    constexpr uint8_t FIFO_DEPTH = 2;

    using AccTile = TileAcc<float, M, N, M, N>;
    using MaxTrackCfg = MaxTrack</*abs*/false, /*gmax*/true, /*rmax*/true,
                                 /*cmp*/false, /*out*/true, kGroupNum>;
    using FixpipeConfig = FixpipeParams<
        LayoutMode_t::NZ2ND, QuantMode_t::NoQuant, ReluPreMode::NoRelu, STPhase::Unspecified, 0,
        AtomicType::AtomicNone, ClipReluMode_t::NOCLIP_RELU, false, MaxTrackCfg>;
    using Pipe = TPipe<FLAG_ID, Direction::DIR_C2V, M * N * sizeof(float), FIFO_DEPTH, 2, true>;

    constexpr uint32_t C2V_BUF = 0x0;
    constexpr uint32_t GMAX_BUF = 0x20000;
    constexpr uint32_t RMAX_BUF = 0x28000;
    Pipe pipe((__gm__ void*)(uint64_t)0x0, C2V_BUF, (uint32_t)0x0, GMAX_BUF, RMAX_BUF);

    AccTile acc;
    TASSIGN(acc, 0x0);
    // 推送前先用 TMATMUL 等填充 acc。
    TPUSH<Pipe, AccTile, FixpipeConfig>(pipe, acc);
}
```

## 示例

### C2V Accumulator Push

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

template <typename T>
AICORE void example_c2v(__gm__ void *fifoMem)
{
    constexpr uint32_t M = 128;
    constexpr uint32_t N = 128;
    constexpr uint32_t FlagID = 0;
    constexpr uint32_t FifoDepth = 2;

    using Pipe = TPipe<FlagID, Direction::DIR_C2V, M * N * sizeof(float), FifoDepth>;
    using AccTile = TileAcc<float, M, N, M, N>;

    Pipe pipe(fifoMem, 0x0, 0x0);
    AccTile acc;
    TASSIGN(acc, 0x0);

    // Fill acc with a cube computation before pushing.
    TPUSH<Pipe, AccTile, TileSplitAxis::TILE_NO_SPLIT>(pipe, acc);
}
```

### V2C Vector Push

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

template <typename T>
AICORE void example_v2c(__gm__ void *fifoMem)
{
    constexpr uint32_t M = 128;
    constexpr uint32_t N = 128;
    constexpr uint32_t FlagID = 0;
    constexpr uint32_t FifoDepth = 2;

    using Pipe = TPipe<FlagID, Direction::DIR_V2C, M * N * sizeof(T), FifoDepth>;
    using VecTile = Tile<TileType::Vec, T, M, N, BLayout::RowMajor, M, N>;

    Pipe pipe(fifoMem, 0x0, 0x0);
    VecTile tile;
    TASSIGN(tile, 0x0);

    TPUSH<Pipe, VecTile, TileSplitAxis::TILE_NO_SPLIT>(pipe, tile);
}
```

### GlobalData推送示例

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

template <typename T>
AICORE void example_globaldata(__gm__ void *fifoMem)
{
    constexpr uint32_t M = 128;
    constexpr uint32_t N = 128;
    constexpr uint32_t FlagID = 0;
    constexpr uint32_t FifoDepth = 2;

    using Pipe = TPipe<FlagID, Direction::DIR_C2V, M * N * sizeof(T), FifoDepth>;
    using SlotGlobal = GlobalTensor<T, Shape<1, 1, 1, M, N>, Stride<1, 1, 1, N, 1>>;
    using VecTile = Tile<TileType::Vec, T, M, N, BLayout::RowMajor, M, N>;

    Pipe pipe(fifoMem, 0x0, 0x0);
    SlotGlobal slot;
    VecTile tile;
    TASSIGN(tile, 0x0);

    TALLOC<Pipe, SlotGlobal, TileSplitAxis::TILE_NO_SPLIT>(pipe, slot);
    TSTORE(slot, tile);
    TPUSH<Pipe, SlotGlobal, TileSplitAxis::TILE_NO_SPLIT>(pipe, slot);
}
```
