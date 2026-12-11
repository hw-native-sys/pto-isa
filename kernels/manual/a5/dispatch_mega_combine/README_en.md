# A5 MegaMoE Dispatch + Combine

This example fuses token dispatch, GMM1, SwiGLU, GMM2, combine and TopK reduction on Ascend A5 with expert parallelism.

| Mode | Weight layout | Transport |
| --- | --- | --- |
| A8W8 (default) | FP8 DN, separate scales | Intra-server MTE / URMA, inter-server URMA |
| A8W4 | ZN32 packed E2M1, separate scales | Intra-server compact MTE |

A8W4 uses one AIV per AIC for weight movement and dequantization. The other AIV handles activations and output processing. A8W8 retains the existing input layout and uses optimized count publication and GMM1 waves on eligible compact configurations. Both precisions use static TopK token ownership and local readiness polling: both AIVs for A8W8, AIV1 for A8W4.

## Source layout

| Directory | Responsibility |
| --- | --- |
| `host/` | Example entry point, input data and accuracy/timing checks |
| `host/runtime/` | MPI, ACL/HCCL/URMA resources and AICPU launch |
| `host/tiling/` | Host tiling, core allocation and workspace planning |
| `common/` | ABI, tiling, layouts, scheduling rules and launch interface shared by Host and Device |
| `op_kernel/` | Mixed-core entry and pipeline, grouped by dispatch, compute, cv, combine, topk, comm and schedule; A8W4 compute under compute/a8w4 |
| `op_kernel/aicpu/` | Two device-side AICPU workers: Stage (metadata, readiness, admission and expert completion) and Producer (GMM task scheduling) |
| `scripts/` | Data generation and AICPU packaging |

## Build and run

Configure ASCEND_HOME_PATH, the compiler and MPICH using a CANN SDK supporting A5 and HCCL SharedPool. The SDK's AArch64 AICPU target compiler is required. The AICPU controller is built with the operator; deployment must satisfy the target device's package-signing requirements.

AICPU packaging reuses the version-pinned CANN common cmake dependency through the repository's existing dependency helper. For offline builds, set CANN_3RD_LIB_PATH to a directory containing cann-cmake/ or the archive for the repository-pinned tag (currently cmake-master-066.tar.gz). Otherwise CMake fetches the dependency when configuring. Python 3 and NumPy are required for data generation.

```bash
# A8W8
bash run.sh --world-size 8 --m 512 --k 7168 --n 4096 \
    --topk 8 --experts 16 --weight-bits 8 --max-output-size 81940

# A8W4
bash run.sh --world-size 8 --m 512 --k 5120 --n 4608 \
    --topk 6 --experts 48 --weight-bits 4 --max-output-size 81940
```

Routing defaults to exact balance (--route-distribution strict_round_robin). M times TopK must be divisible by the number of experts per rank. Select --route-distribution uniform_topk for approximately balanced routing using the historical benchmark's deterministic rank-local random TopK of distinct experts. Changing distribution regenerates routes and reference outputs while allowing matching weights to be reused.

Use --reuse-data to reuse compatible inputs, --output-dir to choose the data directory and --build-only to compile without running. --aicore-num accepts 0 (query the device), 28, 32 or 36, within the physical core count. --first-device specifies the starting physical device.

A8W8 supports --urma. For multi-server runs, set --rank-num-per-server, --device-map server-local and --hostfile as appropriate. URMA uses caller-allocated workspace, PER_PEER direct queues on one physical host (including logical multi-server simulation), and SharedPool automatic jetty selection across physical hosts.

## Validation

The example executes the full fused operator and checks the output against the generated reference. --warmup-iters and --measure-iters control normal end-to-end timing. Logs use the PTO Host logging interface.
