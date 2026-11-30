# Atlas A2/A3 板载 RoCE 异步通信 ST

`tput_async_rdma` 验证远端写，`tget_async_rdma` 验证远端读，`tput_async_notify_rdma` 验证写后 `Set` 和 `AtomicAdd` 通知。

## 构建与运行

按测试环境说明配置 CANN、MPI 和 GoogleTest，并安装 libibverbs 开发头文件。CMake 会在 CANN 的 `include`、`pkg_inc` 和标准包含目录中查找 HCCP 头文件。若安装包未随 `libra.so` 提供这些头文件，可使用匹配版本的 HCOMM 源码，将 `PTO_HCCP_INCLUDE_DIR` 设为其中包含 `hccp.h` 的目录。[测试环境](../../../../../../README.md)

在仓库根目录运行所需的 ST。Atlas A2 和 A3 共用 `-v a3` 入口。默认自动发现各 rank 所选设备的 RoCE IPv4 地址并建链。需要指定地址时，可将 `PTO_ROCE_IPS` 按 MPI rank 顺序填写。[引擎支持表](../../../../../../../docs/zh/isa/comm/README.md#dmaengine)

```bash
python3 tests/script/run_st.py -r npu -v a3 -rb indie -t comm/tput_async_rdma -n 2
python3 tests/script/run_st.py -r npu -v a3 -rb indie -t comm/tget_async_rdma -n 2
python3 tests/script/run_st.py -r npu -v a3 -rb indie -t comm/tput_async_notify_rdma -n 2
```

`-rb indie`（完整写法 `--rdma-backend indie`）选择编译后端；直接调用 CMake 时使用 `-DPTO_RDMA_BACKEND=IN_DIE`。未指定参数时仍兼容环境变量 `PTO_RDMA_BACKEND`；显式参数优先，`-rb none` 可关闭 RDMA 编译。更换后端需要重新构建；使用 `-w/--without-build` 时省略 `-rb`，沿用已有二进制的后端。

运行四 rank 的 PUT 或 GET 时，将 `-n 2` 换为 `-n 4 -g '*4Ranks'`。使用 MPICH Hydra 跨机运行时，通过 `HYDRA_HOST_FILE` 指定主机表的绝对路径，并确保各主机可从相同路径加载程序和 kernel 库。若两台主机各用本机逻辑卡 0，设置 `PTO_RDMA_DEVICE_ID=0`，并在两 rank 命令后加 `-g '*-*4Ranks'` 直接启动两个 rank。

PUT 目标的 `TPutAsyncRdma.RetryAfterPeerMrMismatch` 验证对端显存信息不匹配时建链失败，修正地址后，同一工作区管理器可重新建链并写入原缓冲区。

## Host 初始化

沿用 `CommConfig` / `BuildComm`，将 `backends` 设为 `CommBackend::RDMA`；库负责地址发现和全互连建链。需要手动配置时，使用 `rdma` 和 `exchange` 字段。示例见[初始化代码](rdma_test_context.hpp)。

所有通信完成后，先成功调用 `TryDestroyComm`，再释放显存及借用的外部 HCCL 域。
