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

using namespace pto::comm;
using namespace pto::comm::ccu;

TEST(TReduceCcuDirect, SumRoot0)
{
    st::RunCollectiveDirect<CcuFusionOpKind::Reduce>(CcuReduceKernel<HCCL_REDUCE_SUM, 0>, 0, 0);
}

TEST(TReduceCcuDirect, MaxRoot1)
{
    st::RunCollectiveDirect<CcuFusionOpKind::Reduce>(CcuReduceKernel<HCCL_REDUCE_MAX, 1>, 1, 1);
}

TEST(TReduceCcuDirect, MinRoot1)
{
    st::RunCollectiveDirect<CcuFusionOpKind::Reduce>(CcuReduceKernel<HCCL_REDUCE_MIN, 1>, 1, 2);
}
