# Atlas A2/A3 板载 RoCE 的 Host 异步读写 ST

`hput_async_rdma` 验证 Host 向对端写入数据，`hget_async_rdma` 验证 Host 从对端读取数据。两组用例都由 Host 查询发送完成队列（CQ），并校验传输结果。

## 构建与运行

配置 CANN、MPI 和 GoogleTest，安装 libibverbs 开发头文件。Host 用例还需要与运行库匹配的 HCCP 头文件，以及 Lite 的 `rdma_lite.h` 和 `rdma_lite_common.h`。CMake 会自动查找。若使用外部 HCOMM 源码提供的头文件，可将 `PTO_HCCP_INCLUDE_DIR` 指向其中包含 `hccp.h` 的目录。[测试环境](../../../../../../README.md)

从仓库根目录运行。Atlas A2 和 A3 共用 `-v a3`，`-rb indie` 在构建时选择板载 RoCE。

```bash
python3 tests/script/run_st.py -r npu -v a3 -rb indie -t comm/hput_async_rdma -n 2 -g '*'
python3 tests/script/run_st.py -r npu -v a3 -rb indie -t comm/hget_async_rdma -n 2 -g '*'
```

默认自动发现 RoCE 地址。需要指定地址时，按 MPI rank 顺序设置 `PTO_ROCE_IPS`。跨机使用 MPICH Hydra 时，将 `HYDRA_HOST_FILE` 设为主机表的绝对路径，并确保两端的可执行文件路径相同。若两端各使用本机逻辑卡 0，设置 `PTO_RDMA_DEVICE_ID=0`。

## Host 调用

1. 使用 `#include "communication/host/comm_context.hpp"` 引入建链接口。各 rank 设置 `cfg.backends = CommBackend::RDMA` 和 `cfg.rdma.submitter = RdmaSubmitter::Host` 后调用 `BuildComm`。用 `BuildAsyncSession` 取得会话，`RemoteTensor` 构造对端张量。
2. 包含 `pto/comm/host/comm_async.hpp`。对已注册显存中的连续一维张量调用 `HPUT_ASYNC` 或 `HGET_ASYNC`，单次最多传输 `INT32_MAX` 字节。用返回事件的 `Wait(session)` 等待完成，或用 `Test(session)` 非阻塞查询。[读写示例](rdma_host_test.hpp)
3. 每个域的传输完成且 `TryDestroyComm` 成功后即可释放其显存。若借用外部 HCCL 域，在使用它的 PTO 域全部关闭后再释放。

Host 对每个对端使用一条 QP，并独占轮询其发送 CQ。同一卡上的多个 RDMA 域使用不同的 `rdma.basePort`。Host 和 AIV 分别建域时先建 Host 域。
