# Async RDMA tests for on-board RoCE on Atlas A2/A3

`tput_async_rdma` tests remote writes, `tget_async_rdma` tests remote reads, and `tput_async_notify_rdma` tests writes followed by a `Set` or `AtomicAdd` notification.

## Build and run

Configure CANN, MPI, and GoogleTest, and install the libibverbs development headers. CMake looks for HCCP headers in the CANN `include` and `pkg_inc` directories and the standard include paths. If the installation supplies `libra.so` without the headers, obtain the matching HCOMM source release and set `PTO_HCCP_INCLUDE_DIR` to the directory containing `hccp.h`. [Test environment](../../../../../../README_en.md)

Run the required ST from the repository root. Both Atlas A2 and A3 use `-v a3`. The default discovers each selected device's RoCE IPv4 address and establishes connections. To select addresses explicitly, set `PTO_ROCE_IPS` in MPI rank order. [DMA engines](../../../../../../../docs/en/isa/comm/README.md#dmaengine)

```bash
python3 tests/script/run_st.py -r npu -v a3 -rb indie -t comm/tput_async_rdma -n 2
python3 tests/script/run_st.py -r npu -v a3 -rb indie -t comm/tget_async_rdma -n 2
python3 tests/script/run_st.py -r npu -v a3 -rb indie -t comm/tput_async_notify_rdma -n 2
```

`-rb indie` (long form: `--rdma-backend indie`) selects the compiled backend. For direct CMake configuration, use `-DPTO_RDMA_BACKEND=IN_DIE`. Without an explicit option, the `PTO_RDMA_BACKEND` environment variable remains supported. An explicit option takes precedence; `-rb none` disables RDMA compilation. Changing backends requires a rebuild. With `-w/--without-build`, omit `-rb` to reuse the backend in the existing binary.

For a four-rank PUT or GET, replace `-n 2` with `-n 4 -g '*4Ranks'`. For cross-host runs with MPICH Hydra, set `HYDRA_HOST_FILE` to the absolute path of the hostfile and make the binary and kernel library available at the same paths on each host. If each of two hosts uses local logical device 0, set `PTO_RDMA_DEVICE_ID=0` and add `-g '*-*4Ranks'` to the two-rank command to launch both ranks directly.

The PUT case `TPutAsyncRdma.RetryAfterPeerMrMismatch` checks that connection setup rejects mismatched peer memory information and that the same workspace manager can retry with the corrected information and write to the original buffer.

## Host initialization

Use the existing `CommConfig` / `BuildComm` flow with `backends = CommBackend::RDMA`. The library discovers addresses and connects every participating pair. Use the `rdma` and `exchange` fields for manual configuration. See the [initialization example](rdma_test_context.hpp).

After all communication completes, call `TryDestroyComm` successfully before freeing buffers or destroying a borrowed HCCL communicator.
