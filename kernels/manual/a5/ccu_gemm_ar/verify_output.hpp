/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef CCU_GEMM_AR_VERIFY_OUTPUT_HPP
#define CCU_GEMM_AR_VERIFY_OUTPUT_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace ccu_gemm_ar {

inline float HalfToFloat(uint16_t h)
{
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) {
            float out = 0.0f;
            std::memcpy(&out, &sign, sizeof(out));
            return out;
        }
        while ((mant & 0x0400u) == 0) {
            mant <<= 1;
            --exp;
        }
        ++exp;
        mant &= ~0x0400u;
    } else if (exp == 31) {
        const uint32_t bits = sign | 0x7F800000u | (mant << 13);
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    }
    exp = exp + (127 - 15);
    const uint32_t bits = sign | (exp << 23) | (mant << 13);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

struct OutputCheck {
    float maxDiff{0};
    std::size_t errors{0};

    void Add(uint16_t actual, float expected)
    {
        const float diff = std::fabs(HalfToFloat(actual) - expected);
        if (!std::isfinite(diff)) {
            maxDiff = std::numeric_limits<float>::infinity();
            ++errors;
            return;
        }
        maxDiff = std::max(maxDiff, diff);
        if (diff > 1.0f + 0.01f * std::fabs(expected)) {
            ++errors;
        }
    }
};

} // namespace ccu_gemm_ar

#endif // CCU_GEMM_AR_VERIFY_OUTPUT_HPP
