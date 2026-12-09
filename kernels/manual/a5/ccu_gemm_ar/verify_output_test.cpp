/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <cstdio>

#include "verify_output.hpp"

int main()
{
    ccu_gemm_ar::OutputCheck check;
    check.Add(0x3c00, 1.0f);
    check.Add(0x4000, 1.0f);
    if (check.errors != 0 || check.maxDiff != 1.0f) {
        std::fprintf(stderr, "Finite values within tolerance must pass\n");
        return 1;
    }
    check.Add(0x4400, 1.0f);
    if (check.errors != 1 || check.maxDiff != 3.0f) {
        std::fprintf(stderr, "Finite value outside tolerance must fail\n");
        return 1;
    }
    check = {};
    check.Add(0x7e00, 1.0f);
    if (check.errors != 1 || !std::isinf(check.maxDiff)) {
        std::fprintf(stderr, "FP16 NaN with finite golden must fail\n");
        return 1;
    }
    check.Add(0x7c00, 1.0f);
    check.Add(0x3c00, std::numeric_limits<float>::quiet_NaN());
    if (check.errors != 3 || !std::isinf(check.maxDiff)) {
        std::fprintf(stderr, "Infinite output or NaN golden must fail\n");
        return 1;
    }
    return 0;
}
