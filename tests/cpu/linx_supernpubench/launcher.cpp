/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <pto/cpu/linx/runtime.hpp>
#include <atomic>
#include <cstdio>
#include <array>
#ifndef PES
#define PES 4
#endif
extern "C" int supernpubench_main();
int main()
{
    std::atomic<int> status{0};
    std::vector<std::byte> low(1 << 20), high(16 << 20);
    std::array<pto::linx_cpu::MemoryRegion, 2> regions{{{0, low}, {0x4000800000ULL, high}}};
    try {
        auto invoke = [&] {
            int r = supernpubench_main();
            if (r)
                status.store(r);
        };
#if PES == 1
        pto::linx_cpu::runSmt0(invoke, {.memory = regions});
#elif LINX_BENCH_MASK
        pto::linx_cpu::runBlock(LINX_BENCH_MASK, invoke, {.memory = regions});
#else
        // The old four-PE matrix workloads use a single cooperative
        // SharedTile. Per-LXT STREG must never alias between workers.
        pto::linx_cpu::runCore(invoke, {4, regions});
#endif
    } catch (const std::exception& e) {
        std::fprintf(stderr, "CPU_EXCEPTION: %s\n", e.what());
        return 90;
    }
#if LINX_BENCH_DUMP_BYTES
    constexpr size_t bytes = LINX_BENCH_DUMP_BYTES;
    if (bytes > high.size() - 0x2000)
        return 91;
    auto* file = std::fopen("data/dump.bin", "wb");
    if (!file)
        return 91;
    const auto written = std::fwrite(high.data() + 0x2000, 1, bytes, file);
    if (std::fclose(file) != 0 || written != bytes)
        return 91;
#endif
    return status.load();
}
