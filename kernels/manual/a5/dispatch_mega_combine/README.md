# A5 MegaMoE Dispatch + Combine

本示例在昇腾 A5 上融合 Token Dispatch、GMM1、SwiGLU、GMM2、Combine 和 TopK 归约，支持 EP 并行。

## 支持范围

| 模式 | Weight 布局 | 通信 |
| --- | --- | --- |
| A8W8（默认） | FP8 DN，Scale 独立 | 单机 MTE / URMA，多机 URMA |
| A8W4 | ZN32 packed E2M1，Scale 独立 | 单机 compact MTE |

A8W4 使用每个 AIC 对应的单 AIV 进行权重搬运及反量化，另一 AIV 执行激活和输出处理。A8W8 保持原有输入布局；满足 compact 路径条件时，使用优化后的计数发布及 GMM1 Wave。两种精度均由 AIV 静态切分 TopK Token 并感知数据就绪，A8W8 使用双 AIV，A8W4 使用 AIV1。

## 目录结构

| 目录 | 职责 |
| --- | --- |
| `host/` | 示例入口、数据准备与精度/性能验证 |
| `host/runtime/` | MPI、ACL/HCCL/URMA 资源与 AICPU 启停 |
| `host/tiling/` | Host 侧 Tiling、核分配与 Workspace 规划 |
| `common/` | Host 与 Device 共用的 ABI、Tiling、布局、调度规则及 Launch 接口 |
| `op_kernel/` | 混合核入口与融合流水；按 dispatch、compute、cv、combine、topk、comm、schedule 分组，A8W4 专用计算在 compute/a8w4 |
| `op_kernel/aicpu/` | Device 侧两个 AICPU Worker：Stage（Metadata、Ready 扫描、阶段准入与 Expert 完成进度）和 Producer（GMM 任务调度） |
| `scripts/` | 数据生成及 AICPU 软件包构建 |

## 构建与运行

使用支持 A5 和 HCCL SharedPool 的 CANN SDK，并配置 ASCEND_HOME_PATH、编译器和 MPICH。构建还需要 SDK 提供的 AArch64 AICPU 目标编译器。AICPU 控制器与算子共同构建，运行时使用对应的 AICPU 软件包，部署时须满足目标设备的软件包签名要求。

AICPU 打包通过仓库现有的依赖机制复用固定版本的 CANN 公共 cmake 工具。离线编译时，将 CANN_3RD_LIB_PATH 指向包含 cann-cmake/ 目录或仓库固定版本压缩包（当前为 cmake-master-066.tar.gz）的目录；否则 CMake 在配置阶段获取该依赖。数据生成需要 Python 3 和 NumPy。

```bash
# A8W8
bash run.sh --world-size 8 --m 512 --k 7168 --n 4096 \
    --topk 8 --experts 16 --weight-bits 8 --max-output-size 81940

# A8W4
bash run.sh --world-size 8 --m 512 --k 5120 --n 4608 \
    --topk 6 --experts 48 --weight-bits 4 --max-output-size 81940
```

默认使用绝对均衡路由（--route-distribution strict_round_robin）：每个专家接收相同数量的 Token，要求 M × TopK 可被每卡专家数整除。指定 --route-distribution uniform_topk 可使用近似均衡路由，每个 Token 从全局专家中均匀随机选择互不重复的 TopK，沿用历史性能测试的按 Rank 固定随机种子算法。切换模式时重新生成路由和参考输出，匹配的静态权重仍可复用。

使用 --reuse-data 可复用匹配的输入数据，--output-dir 指定数据目录，--build-only 仅构建。--aicore-num 支持 0（查询设备）、28、32、36，不得超过物理核数。--first-device 指定起始物理设备号。

A8W8 支持 --urma；跨机运行时，--rank-num-per-server 指定每台机器的 rank 数，--device-map server-local 与 --hostfile 配合设置设备映射。URMA 使用调用方分配的 workspace；物理单机（含逻辑多机模拟）使用 PER_PEER 直连队列，实际多机使用 SharedPool 自动 Jetty 配置。

## 验证

运行完整融合算子，使用生成的参考结果验证精度。--warmup-iters、--measure-iters 控制正常的端到端计时。日志使用 PTO Host 日志接口。
