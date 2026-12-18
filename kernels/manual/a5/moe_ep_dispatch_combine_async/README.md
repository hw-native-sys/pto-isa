# MoE EP Dispatch 与 Combine 异步通信算子示例

[English](README_en.md)

## 概览

本示例基于 PTO-ISA 实现 MoE 专家并行（EP）的异步 Dispatch 和 Combine 算子。Dispatch 将输入 Token 路由到专家所在 Rank 并生成路由元信息；Combine 根据元信息将专家计算结果回传到源 Rank 并恢复原始 Token 顺序。两个算子各自具有独立的 Issue 和 Epilogue 内核，联合示例在两者之间构造参考专家计算结果。

## 支持的 AI 处理器

- Ascend A5（Ascend950PR、Ascend950DT）

## 目录结构

| 目录 / 文件 | 说明 |
| --- | --- |
| common/ | 算子接口、路由与通道映射、Tiling、通信窗口布局和传输定义 |
| kernel/ | Dispatch 和 Combine 的四个独立 Issue、Epilogue 内核 |
| host/ | 公共资源管理、网络路由、Tiling、算子调用和结果校验 |
| scripts/ | 输入数据准备与输出校验 |
| run.sh | 构建、准备数据与运行入口 |

## 算子说明

### Dispatch

#### 计算功能

设每 Rank 输入 Token 数为 Mᵣ，隐藏维度为 H，路由专家数为 K。对于每个 Token 的 K 个专家，将 Token、量化 Scale 和路由权重发送至相应专家所在的 Rank。同一个 Token 在同一目标 Rank 上只传输一次，接收端根据实际专家命中数展开输出行。

设 R 为当前 Rank 收到的专家命中总数，U 为去重后接收的 Token 总数。

#### 规格

| 项目 | 数据类型 / 形状 |
| --- | --- |
| 输入 Token | FP8 E4M3FN，[Mᵣ, H] |
| 输入量化 Scale | FP32，[Mᵣ, H/128] |
| 输入 TopK 专家索引 | INT32（输入文件支持 INT32 和 INT64），[Mᵣ, K] |
| 输入 TopK 权重 | FP32，[Mᵣ, K] |
| 接收 Token | FP8 E4M3FN，[R, H] |
| 接收量化 Scale | FP32，[R, H/128] |
| 接收路由权重 | FP32，[R] |
| 接收源信息 | INT32，[R, 5]：源 Rank、Token 索引、TopK 索引、紧凑 Slot、输出行 |
| 各源 Rank 的接收 Token 数 | INT32，[8] |
| 各本地专家命中数 | INT64，[32] |
| 接收 Rank 前缀偏移 | INT32，[9] |
| 本地接收反向索引 | INT32，[Mᵣ, K] |
| 紧凑 Slot 行映射 | INT32，Slot 结束偏移 [R]（前 U 项有效）、行索引 [R] |
| 各目标 Rank 的紧凑发送列表 | INT32，[8, Mᵣ + 1]，每行首项为该 Rank 的发送 Token 数 |

### Combine

#### 计算功能

设当前 Rank 的专家输出行数为 R，源 Rank 输入 Token 数为 Mᵣ，隐藏维度为 H，路由专家数为 K。

每条远端路由分别回传一行 BF16 专家结果及其 FP32 路由权重，源 Rank 按 Token 索引和 TopK 索引接收。本地专家结果通过本地接收反向索引直接读取。

源 Rank 按原始 TopK 索引从 0 到 K − 1 的顺序，将各专家结果转换为 FP32 并依次累加，最后将累加结果舍入为 BF16。TopK 权重按原始位置恢复，Combine 不重复乘权。

#### 规格

| 项目 | 数据类型 / 形状 |
| --- | --- |
| 输入专家计算结果 | BF16，[R, H] |
| 输入接收路由权重 | FP32，[R] |
| 输入路由元信息 | INT32，[R, 5] |
| 输入 Rank 前缀偏移 | INT32，[9] |
| 输入本地接收反向索引 | INT32，[Mᵣ, K]，远端路由对应的值为 −1 |
| 输入 TopK 专家索引 | INT32，[Mᵣ, K] |
| 输出 Token | BF16，[Mᵣ, H] |
| 输出 TopK 权重 | FP32，[Mᵣ, K] |

## 优化说明

- Dispatch 对发往同一目标 Rank 的 Token 去重，接收端按专家分组展开输出行。
- Combine 使用一次异步 Gather 写入回传一行专家结果和对应的路由权重。
- 各通道按序提交数据和完成通知，Epilogue 等待远端数据就绪并回收发送完成事件。

## Tiling 参数

| 参数 | 取值 |
| --- | --- |
| EP Rank 数 | 8 |
| 总专家数 / 每 Rank 专家数 | 256 / 32 |
| K | 6 |
| 每 Rank Token 容量 M（示例） | 2048、16384 |
| 隐藏维度 H | 联合运行时为 7168；单独 Dispatch 支持不超过 8192 的 128 正整数倍 |
| 逻辑 AIV 数 | 64，每个 Rank 对应 8 个 |
| Dispatch 打包粒度 | 每批最多 256 个去重 Token |
| Combine 回传粒度 | 每次写入 1 行专家结果及其权重 |

实际可运行形状还受通信窗口及设备内存容量限制。示例数据中 Mᵣ = max(1, M − rank)。

## 整体架构

1. Host 根据各 Rank 的 TopK 路由核对接收行数，再初始化 Dispatch 通信域、通信窗口和工作区，并生成 Tiling。
2. Dispatch Issue 计算路由与计数、打包紧凑 Token 并提交异步通信；Dispatch Epilogue 展开接收专家行并等待通信完成。
3. Host 根据 Dispatch 路由元信息构造示例 BF16 专家结果，并初始化独立的 Combine 通信域和通信窗口。
4. Combine Issue 逐行异步回传远端专家结果和权重。Combine Epilogue 按 TopK 顺序合并本地和远端结果，并恢复路由权重。

两个算子采用一致的拓扑路由选择。当 Mesh 与多级交换网络均存在完整可达路径时，每个远端 Rank 的 8 个通道在两类网络间交替分配，否则 8 个通道共享选定的可达路径。

## 构建与运行

依赖支持目标处理器的 CANN、PTO-ISA、CMake、C++ 编译器及 MPICH。数据准备及校验需要 Python 3、支持 FP8 的 PyTorch 和 NumPy。

按安装方式配置 CANN 和 MPI 环境后，在本示例目录下执行：

~~~bash
bash run.sh --build-only
~~~

确保 8 个设备可用后，选择以下任一组形状准备数据并运行。输入数据保存在 build/fixture 下，运行时自动读取；切换形状时重新准备数据。默认联合运行 Dispatch 和 Combine。

### M = 16384

~~~bash
bash run.sh --prepare-data --world-size 8 --m 16384 --hidden 7168 --topk 6 --experts 256
bash run.sh --run --world-size 8 --m 16384 --hidden 7168 --topk 6 --experts 256
~~~

### M = 2048

~~~bash
bash run.sh --prepare-data --world-size 8 --m 2048 --hidden 7168 --topk 6 --experts 256
bash run.sh --run --world-size 8 --m 2048 --hidden 7168 --topk 6 --experts 256
~~~

单独运行 Dispatch 时，准备对应形状的数据并指定 --mode dispatch：

~~~bash
bash run.sh --run --mode dispatch --world-size 8 --m 2048 --hidden 7168 --topk 6 --experts 256
~~~

| 参数 | 说明 |
| --- | --- |
| --mode | all（默认）：Dispatch 与 Combine 联合运行；dispatch：单独运行 Dispatch |
| --world-size | EP Rank 数（8） |
| --m | 每 Rank Token 容量（示例 2048、16384） |
| --hidden | 隐藏维度（联合运行时为 7168；单独 Dispatch 支持不超过 8192 的 128 正整数倍） |
| --topk | 每 Token 路由专家数（6） |
| --experts | 总专家数（256，即每 Rank 32 个） |
| --seed | 准备输入数据时使用的随机种子 |
| --first-device | 起始设备编号 |
| MPICH_ROOT、CANN_SETUP | MPI 安装根目录；如未预先加载 CANN 环境，设置 CANN 环境脚本 |
