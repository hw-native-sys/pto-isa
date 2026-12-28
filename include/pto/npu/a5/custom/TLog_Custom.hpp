/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef TLOG_CUSTOM_HPP
#define TLOG_CUSTOM_HPP

#include "common.hpp"

namespace pto {
template <typename T>
PTO_INTERNAL void LogPrecisionImpl(RegTensor<T>& dstReg, RegTensor<T>& srcReg, MaskReg& mask)
{
    if constexpr (std::is_same_v<T, half>) {
        // A5 vln accepts half subnormals directly. Scaling and adding a rounded
        // half correction would round the logarithm twice.
        vln(dstReg, srcReg, mask, MODE_ZEROING);
    } else {
        constexpr float minNormal = 0x1p-126f;
        constexpr float scale = 0x1p23f;
        constexpr float correction = -15.9423851528787421f; // -23 * ln(2)
        MaskReg subnormal;
        RegTensor<T> scaled, input, logarithm;
        vcmps_lt(subnormal, srcReg, minNormal, mask);
        vmuls(scaled, srcReg, scale, mask);
        vsel(input, scaled, srcReg, subnormal);
        vln(logarithm, input, mask, MODE_ZEROING);
        vadds(scaled, logarithm, correction, mask, MODE_ZEROING);
        vsel(dstReg, scaled, logarithm, subnormal);
    }
}
} // namespace pto

#endif
