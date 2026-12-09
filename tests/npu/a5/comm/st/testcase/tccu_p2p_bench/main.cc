/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <cstdlib>

#include "../ccu_test_main.hpp"
#include "payload_benchmark.hpp"
#include "queue_benchmark.hpp"

using namespace pto::comm::ccu::st;

using CcuP2pBench = CcuP2pTest;

TEST_F(CcuP2pBench, DISABLED_PayloadBenchmark)
{
    if (ranks != 2) {
        GTEST_SKIP() << "Two MPI ranks are required";
    }
    ASSERT_TRUE(device.AcquireChannels());
    payload_bench::Run(device, rank, std::getenv("PTO_CCU_PAYLOAD_BENCH_SMOKE") != nullptr);
}

TEST_F(CcuP2pBench, DISABLED_QueueBenchmark)
{
    if (ranks != 2) {
        GTEST_SKIP() << "Two MPI ranks are required";
    }
    ASSERT_TRUE(device.AcquireChannels());
    queue_bench::Run(device, rank, std::getenv("PTO_CCU_QUEUE_BENCH_SMOKE") != nullptr);
}

int main(int argc, char** argv) { return pto::comm::ccu::st::RunCcuStMain(argc, argv, nullptr); }
