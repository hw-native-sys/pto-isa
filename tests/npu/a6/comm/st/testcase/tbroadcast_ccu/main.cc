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

extern "C" int tbroadcast_ccu_trigger_launch(void* stream, uint64_t ckeVA, uint32_t mask);

namespace {

using namespace pto::comm;
using namespace pto::comm::ccu;

int Trigger(void* stream, uint64_t, uint64_t, int, int, const CcuGateDescriptor& gate)
{
    return tbroadcast_ccu_trigger_launch(stream, gate.mmioAddr, gate.mask);
}

TEST(TBroadcastCcuTest, Float_1024_Root0_2Ranks)
{
    st::RunCcuTrigger<CcuFusionOpKind::Broadcast>(CcuBroadcastKernel<0>, 0, 2, Trigger);
}

TEST(TBroadcastCcuTest, Float_1024_Root0_4Ranks)
{
    st::RunCcuTrigger<CcuFusionOpKind::Broadcast>(CcuBroadcastKernel<0>, 0, 4, Trigger);
}

TEST(TBroadcastCcuTest, Float_1024_Root1)
{
    st::RunCcuTrigger<CcuFusionOpKind::Broadcast>(CcuBroadcastKernel<1>, 1, 0, Trigger);
}

} // namespace

int main(int argc, char** argv) { return pto::comm::ccu::st::RunCcuStMain(argc, argv, nullptr); }
