/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "../ccu_test_main.hpp"

extern "C" int treduce_ccu_trigger_launch(void* stream, uint64_t ckeVA, uint32_t mask);

extern "C" int treduce_ccu_fused_launch(
    void* stream, uint64_t inputVA, uint64_t outputVA, uint32_t rank, int ranks, float fillValue, uint64_t ckeVA,
    uint32_t mask);

namespace {

using namespace pto::comm;
using namespace pto::comm::ccu;

int Trigger(void* stream, uint64_t, uint64_t, int, int, const CcuGateDescriptor& gate)
{
    return treduce_ccu_trigger_launch(stream, gate.mmioAddr, gate.mask);
}

int TriggerAivStore(void* stream, uint64_t input, uint64_t output, int rank, int ranks, const CcuGateDescriptor& gate)
{
    return treduce_ccu_fused_launch(
        stream, input, output, rank, ranks, static_cast<float>(rank + 1), gate.mmioAddr, gate.mask);
}

TEST(TReduceCcuTest, Float_1024_Sum_2Ranks)
{
    st::RunCcuTrigger<CcuFusionOpKind::Reduce>(CcuReduceKernel<HCCL_REDUCE_SUM, 0, HCCL_DATA_TYPE_FP32>, 0, 2, Trigger);
}

TEST(TReduceCcuTest, Float_1024_Sum_4Ranks)
{
    st::RunCcuTrigger<CcuFusionOpKind::Reduce>(CcuReduceKernel<HCCL_REDUCE_SUM, 0, HCCL_DATA_TYPE_FP32>, 0, 4, Trigger);
}

TEST(TReduceCcuTest, Root1_Float_1024_Sum)
{
    st::RunCcuTrigger<CcuFusionOpKind::Reduce>(CcuReduceKernel<HCCL_REDUCE_SUM, 1, HCCL_DATA_TYPE_FP32>, 1, 0, Trigger);
}

TEST(TReduceCcuTest, Fused_Float_1024_Sum_2Ranks)
{
    st::RunCcuTrigger<CcuFusionOpKind::Reduce>(
        CcuReduceKernel<HCCL_REDUCE_SUM, 0, HCCL_DATA_TYPE_FP32>, 0, 2, TriggerAivStore, true);
}

TEST(TReduceCcuTest, Fused_Float_1024_Sum_4Ranks)
{
    st::RunCcuTrigger<CcuFusionOpKind::Reduce>(
        CcuReduceKernel<HCCL_REDUCE_SUM, 0, HCCL_DATA_TYPE_FP32>, 0, 4, TriggerAivStore, true);
}

} // namespace

int main(int argc, char** argv) { return pto::comm::ccu::st::RunCcuStMain(argc, argv, nullptr); }
