# Asynchronous Host RDMA tests for on-board RoCE on Atlas A2/A3

`hput_async_rdma` tests Host writes to a peer. `hget_async_rdma` tests Host reads from a peer. Both tests poll the send completion queue (CQ) on the Host and verify the transferred data.

## Build and run

Configure CANN, MPI and GoogleTest, and install the libibverbs development headers. Host tests also require HCCP headers matching the runtime and the Lite headers `rdma_lite.h` and `rdma_lite_common.h`. CMake searches for these headers automatically. To use headers from a separate HCOMM source tree, set `PTO_HCCP_INCLUDE_DIR` to its directory containing `hccp.h`. [Test environment](../../../../../../README_en.md)

Run from the repository root. Both Atlas A2 and A3 use `-v a3`. The `-rb indie` option selects on-board RoCE at build time.

```bash
python3 tests/script/run_st.py -r npu -v a3 -rb indie -t comm/hput_async_rdma -n 2 -g '*'
python3 tests/script/run_st.py -r npu -v a3 -rb indie -t comm/hget_async_rdma -n 2 -g '*'
```

RoCE addresses are discovered automatically. To supply them explicitly, set `PTO_ROCE_IPS` in MPI rank order. For cross-host runs with MPICH Hydra, set `HYDRA_HOST_FILE` to the absolute hostfile path and place the executable at the same path on each host. If both hosts use local logical device 0, set `PTO_RDMA_DEVICE_ID=0`.

## Host API

1. Use `#include "communication/host/comm_context.hpp"` for domain setup. On each rank, set `cfg.backends = CommBackend::RDMA` and `cfg.rdma.submitter = RdmaSubmitter::Host` before calling `BuildComm`. Use `BuildAsyncSession` to obtain a session and `RemoteTensor` to construct the peer tensor.
2. Include `pto/comm/host/comm_async.hpp`. Call `HPUT_ASYNC` or `HGET_ASYNC` on contiguous 1D tensors in registered device memory, up to `INT32_MAX` bytes per operation. Use the returned event's `Wait(session)` to wait for completion or `Test(session)` to poll without blocking. [Transfer example](rdma_host_test.hpp)
3. Free each domain's buffers after its transfers complete and `TryDestroyComm` succeeds. Keep a borrowed HCCL communicator alive until every PTO domain using it has closed.

The Host uses one QP per peer and polls its send CQ exclusively. Use distinct `rdma.basePort` values for domains sharing a device. When creating separate Host and AIV domains, create the Host domain first.
