/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

// Standalone host regression for TMATMUL / TMATMUL_ACC / TMATMUL_BIAS / TGEMV
// valid-shape assertions across CPU-SIM (-D__CPU_SIM) and host-stubbed NPU
// headers (-DTEST_NPU_A2A3 or -DTEST_NPU_A5 with -D_DEBUG).
//
// Compile & run:
//   clang++ -std=c++20 -D__CPU_SIM -Iinclude tests/cpu/tmatmul_valid_shape_assert.cpp -o /tmp/tmatmul_cpu && /tmp/tmatmul_cpu
//   clang++ -std=c++20 -D__CPU_SIM -D_DEBUG -DTEST_NPU_A2A3 -Iinclude tests/cpu/tmatmul_valid_shape_assert.cpp -o /tmp/tmatmul_a2a3 && /tmp/tmatmul_a2a3
//   clang++ -std=c++20 -D__CPU_SIM -D_DEBUG -DTEST_NPU_A5 -Iinclude tests/cpu/tmatmul_valid_shape_assert.cpp -o /tmp/tmatmul_a5 && /tmp/tmatmul_a5

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if defined(__CPU_SIM) && !defined(TEST_NPU_A2A3) && !defined(TEST_NPU_A5)
#include <sys/wait.h>
#include <unistd.h>
#include <pto/pto-inst.hpp>

using namespace pto;

template <typename Fn>
static void ExpectAssertAbort(const char* name, Fn&& fn)
{
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        std::fclose(stderr);
        fn();
        std::_Exit(0);
    }
    int status = 0;
    pid_t waited = waitpid(pid, &status, 0);
    if (waited != pid || !WIFSIGNALED(status) || WTERMSIG(status) != SIGABRT) {
        std::fprintf(stderr, "FAIL: %s did not abort on assertion (waited=%d, status=%d)\n", name, waited, status);
        std::abort();
    }
}

int main()
{
    using Left16x16 = Tile<TileType::Left, float, 16, 16, BLayout::ColMajor, DYNAMIC, DYNAMIC, SLayout::RowMajor, 512>;
    using Right16x16 = Tile<TileType::Right, float, 16, 16, BLayout::RowMajor, DYNAMIC, DYNAMIC, SLayout::ColMajor, 512>;
    using Acc16x16 = Tile<TileType::Acc, float, 16, 16, BLayout::ColMajor, DYNAMIC, DYNAMIC, SLayout::RowMajor, 512>;
    using Bias1x16 = Tile<TileType::Bias, float, 1, 16, BLayout::RowMajor, 1, DYNAMIC, SLayout::NoneBox, 512>;

    auto makeA = [&](int vr, int vc) {
        Left16x16 t(vr, vc);
        TASSIGN(t, 0x0);
        return t;
    };
    auto makeB = [&](int vr, int vc) {
        Right16x16 t(vr, vc);
        TASSIGN(t, 0x0);
        return t;
    };
    auto makeC = [&](int vr, int vc, uint64_t addr = 0x0) {
        Acc16x16 t(vr, vc);
        TASSIGN(t, addr);
        return t;
    };
    auto makeBias = [&](int vc) {
        Bias1x16 t(vc);
        TASSIGN(t, 0x0);
        return t;
    };

    // 1. Valid exact match and valid NZ-unalign (cValid <= m, cValid <= n) must pass.
    {
        auto a = makeA(16, 16);
        auto b = makeB(16, 16);
        auto c = makeC(14, 9, 0x0);
        auto cIn = makeC(14, 9, 0x1000);
        auto bias = makeBias(16);
        TMATMUL(c, a, b);
        TMATMUL_ACC(c, cIn, a, b); // Distinct accIn/accOut allowed on CPU-SIM when valid shapes match
        TMATMUL_BIAS(c, a, b, bias);
    }

    // 2. cMatrix validRow > m (DeepSeek V4 Family 2 / Bucket B: c=16 vs a=5 or 8) must abort.
    ExpectAssertAbort("cpu_c_valid_row_gt_m", [&] {
        auto a = makeA(5, 16);
        auto b = makeB(16, 16);
        auto c = makeC(16, 16);
        TMATMUL(c, a, b);
    });

    // 3. cMatrix validCol > n (hc_pre_linear: c=16 vs b=12) must abort.
    ExpectAssertAbort("cpu_c_valid_col_gt_n", [&] {
        auto a = makeA(16, 16);
        auto b = makeB(16, 12);
        auto c = makeC(16, 16);
        TMATMUL(c, a, b);
    });

    // 4. Inner K mismatch (aValidCol != bValidRow) must abort.
    ExpectAssertAbort("cpu_inner_k_mismatch", [&] {
        auto a = makeA(16, 16);
        auto b = makeB(8, 16);
        auto c = makeC(16, 16);
        TMATMUL(c, a, b);
    });

    // 5. cOutMatrix vs cInMatrix valid-shape mismatch must abort.
    ExpectAssertAbort("cpu_acc_in_out_valid_mismatch", [&] {
        auto a = makeA(16, 16);
        auto b = makeB(16, 16);
        auto cOut = makeC(16, 16, 0x0);
        auto cIn = makeC(8, 16, 0x1000);
        TMATMUL_ACC(cOut, cIn, a, b);
    });

    // 6. bias validCol < n must abort.
    ExpectAssertAbort("cpu_bias_valid_col_lt_n", [&] {
        auto a = makeA(16, 16);
        auto b = makeB(16, 16);
        auto c = makeC(16, 16);
        auto bias = makeBias(8);
        TMATMUL_BIAS(c, a, b, bias);
    });

    std::printf("PASS: cpu TMatmul valid-shape assertions (6/6)\n");
    return 0;
}

#elif defined(TEST_NPU_A2A3) || defined(TEST_NPU_A5)
#include <stdexcept>
#include <string>

struct TrapException : std::runtime_error {
    TrapException() : std::runtime_error("PTO_ASSERT trap") {}
};

[[noreturn]] inline void trap() { throw TrapException(); }

namespace cce {
template <typename... Args>
inline int printf(const char* fmt, Args... args);
}

// Minimal device intrinsic stubs for host-side NPU header testing.
template <typename... Args>
inline void mad(Args&&...) {}
template <typename... Args>
inline void mad_mx(Args&&...) {}

#if defined(TEST_NPU_A2A3)
#define __biasbuf__
#else
#define PTO_NPU_ARCH_A5 1
#endif

#include <pto/common/cpu_stub.hpp>
#include <pto/common/pto_tile.hpp>
#include <pto/common/utils.hpp>

#if defined(TEST_NPU_A2A3)
#include <pto/npu/a2a3/TMatmul.hpp>
#else
#include <pto/npu/a5/TMatmul.hpp>
#endif

using namespace pto;

template <typename TileT>
struct HostTile : TileT {
    using TileT::TileT;
    void Bind(typename TileT::DType* ptr) { this->data() = ptr; }
};

template <typename Fn>
static void ExpectTrap(const char* name, Fn&& fn)
{
    bool trapped = false;
    try {
        fn();
    } catch (const TrapException&) {
        trapped = true;
    }
    if (!trapped) {
        std::fprintf(stderr, "FAIL: %s did not trigger PTO_ASSERT trap()\n", name);
        std::abort();
    }
}

int main()
{
    using Left16x16 = HostTile<Tile<TileType::Left, float, 16, 16, BLayout::ColMajor, DYNAMIC, DYNAMIC, SLayout::RowMajor, 512>>;
    using Right16x16 = HostTile<Tile<TileType::Right, float, 16, 16, BLayout::RowMajor, DYNAMIC, DYNAMIC, SLayout::ColMajor, 512>>;
    using Acc16x16 = HostTile<Tile<TileType::Acc, float, 16, 16, BLayout::ColMajor, DYNAMIC, DYNAMIC, SLayout::RowMajor, 512>>;
    using Bias1x16 = HostTile<Tile<TileType::Bias, float, 1, 16, BLayout::RowMajor, 1, DYNAMIC, SLayout::NoneBox, 512>>;

    alignas(64) float aBuf[256] = {};
    alignas(64) float bBuf[256] = {};
    alignas(64) float cBuf[256] = {};
    alignas(64) float biasBuf[16] = {};

    auto makeA = [&](int vr, int vc) {
        Left16x16 t(vr, vc);
        t.Bind(aBuf);
        return t;
    };
    auto makeB = [&](int vr, int vc) {
        Right16x16 t(vr, vc);
        t.Bind(bBuf);
        return t;
    };
    auto makeC = [&](int vr, int vc) {
        Acc16x16 t(vr, vc);
        t.Bind(cBuf);
        return t;
    };
    auto makeBias = [&](int vc) {
        Bias1x16 t(vc);
        t.Bind(biasBuf);
        return t;
    };

    // 1. Valid exact match and valid NZ-unalign (cValid <= m, cValid <= n) must succeed.
    {
        auto a = makeA(16, 16);
        auto b = makeB(16, 16);
        auto c = makeC(14, 9);
        auto bias = makeBias(16);
        TMATMUL_IMPL(c, a, b);
        TMATMUL_ACC_IMPL(c, c, a, b);
#if defined(TEST_NPU_A2A3)
        TMATMUL_BIAS_IMPL(c, a, b, bias);
#else
        CheckMadBiasValidShape(bias, 16);
#endif
    }

    // 2. DeepSeek V4 Family 2 / Bucket B: c.validRow=16 > a.validRow=5 -> must trap!
    ExpectTrap("npu_c_valid_row_gt_m", [&] {
        auto a = makeA(5, 16);
        auto b = makeB(16, 16);
        auto c = makeC(16, 16);
        TMATMUL_ACC_IMPL(c, c, a, b);
    });

    // 3. hc_pre_linear pattern: c.validCol=16 > b.validCol=12 -> must trap!
    ExpectTrap("npu_c_valid_col_gt_n", [&] {
        auto a = makeA(16, 16);
        auto b = makeB(16, 12);
        auto c = makeC(16, 16);
        TMATMUL_IMPL(c, a, b);
    });

    // 4. Inner K mismatch (a.validCol != b.validRow) -> must trap!
    ExpectTrap("npu_inner_k_mismatch", [&] {
        auto a = makeA(16, 16);
        auto b = makeB(8, 16);
        auto c = makeC(16, 16);
        TMATMUL_IMPL(c, a, b);
    });

    // 5. Same address cOut/cIn with mismatched valid shapes -> must trap!
    ExpectTrap("npu_acc_in_out_valid_mismatch", [&] {
        auto a = makeA(16, 16);
        auto b = makeB(16, 16);
        auto cOut = makeC(16, 16);
        auto cIn = makeC(8, 16);
        TMATMUL_ACC_IMPL(cOut, cIn, a, b);
    });

    // 6. Bias validCol < n -> must trap!
    ExpectTrap("npu_bias_valid_col_lt_n", [&] {
        auto a = makeA(16, 16);
        auto b = makeB(16, 16);
        auto c = makeC(16, 16);
        auto bias = makeBias(8);
#if defined(TEST_NPU_A2A3)
        TMATMUL_BIAS_IMPL(c, a, b, bias);
#else
        CheckMadBiasValidShape(bias, 16);
#endif
    });

    // 7. TGEMV valid row check (a.validRow != 1 or c.validRow != 1) -> must trap!
    ExpectTrap("npu_tgemv_valid_row_ne_1", [&] {
        auto a = makeA(2, 16);
        auto b = makeB(16, 16);
        auto c = makeC(1, 16);
        TGEMV_IMPL(c, a, b);
    });

#if defined(TEST_NPU_A2A3)
    std::printf("PASS: npu/a2a3 TMatmul valid-shape PTO_ASSERT (7/7)\n");
#else
    std::printf("PASS: npu/a5 TMatmul valid-shape PTO_ASSERT (7/7)\n");
#endif
    return 0;
}
#else
#error "Define __CPU_SIM, TEST_NPU_A2A3, or TEST_NPU_A5"
#endif
