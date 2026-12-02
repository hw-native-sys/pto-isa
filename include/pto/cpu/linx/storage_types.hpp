/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_CPU_LINX_STORAGE_TYPES_HPP
#define PTO_CPU_LINX_STORAGE_TYPES_HPP

#include <stdint.h>

// Scalar carriers for the Linx CPU simulator.
using __fp32 = float;
using __half = _Float16;

#define PTO_LINX_STORAGE_TYPE(NAME, STORAGE) \
    struct NAME {                            \
        STORAGE data;                        \
    }

PTO_LINX_STORAGE_TYPE(__tf32, uint32_t);
PTO_LINX_STORAGE_TYPE(__hf32, uint32_t);
#include <pto/cpu/linx/bfloat16.hpp>
PTO_LINX_STORAGE_TYPE(__hif8, uint8_t);
PTO_LINX_STORAGE_TYPE(__fp8_e4m3, uint8_t);
PTO_LINX_STORAGE_TYPE(__fp8_e5m2, uint8_t);
PTO_LINX_STORAGE_TYPE(__fp8_e6m2, uint8_t);
PTO_LINX_STORAGE_TYPE(__fp8_rcpe6m2, uint8_t);
PTO_LINX_STORAGE_TYPE(__fp6_e3m2, uint8_t);
PTO_LINX_STORAGE_TYPE(__fp6_e2m3, uint8_t);
PTO_LINX_STORAGE_TYPE(__fp4_e2m1x2, uint8_t);
PTO_LINX_STORAGE_TYPE(__fp4_e1m2x2, uint8_t);
PTO_LINX_STORAGE_TYPE(__fp8_e8m0, uint8_t);
PTO_LINX_STORAGE_TYPE(__fp4_hif4x2, uint8_t);
PTO_LINX_STORAGE_TYPE(__int4x2, int8_t);
PTO_LINX_STORAGE_TYPE(__uint4x2, uint8_t);
PTO_LINX_STORAGE_TYPE(__fp16x2, uint32_t);
PTO_LINX_STORAGE_TYPE(__bf16x2, uint32_t);
PTO_LINX_STORAGE_TYPE(__uint16x2, uint32_t);
PTO_LINX_STORAGE_TYPE(__int16x2, uint32_t);
PTO_LINX_STORAGE_TYPE(__fp8_e4m3x4, uint32_t);
PTO_LINX_STORAGE_TYPE(__fp8_e5m2x4, uint32_t);
PTO_LINX_STORAGE_TYPE(__uint8x4, uint32_t);
PTO_LINX_STORAGE_TYPE(__int8x4, uint32_t);
PTO_LINX_STORAGE_TYPE(__fp8_e6m2x2, uint16_t);
PTO_LINX_STORAGE_TYPE(__fp8_e4m3x2, uint16_t);
PTO_LINX_STORAGE_TYPE(__fp8_e5m2x2, uint16_t);

#undef PTO_LINX_STORAGE_TYPE

#define __tf32_STORAGE(value) ((value).data)
#define __hf32_STORAGE(value) ((value).data)
#define __blkc_bf16_STORAGE(value) ((value).data)
#define __hif8_STORAGE(value) ((value).data)
#define __fp8_e4m3_STORAGE(value) ((value).data)
#define __fp8_e5m2_STORAGE(value) ((value).data)
#define __fp8_e6m2_STORAGE(value) ((value).data)
#define __fp8_rcpe6m2_STORAGE(value) ((value).data)
#define __fp6_e3m2_STORAGE(value) ((value).data)
#define __fp6_e2m3_STORAGE(value) ((value).data)
#define __fp4_e2m1x2_STORAGE(value) ((value).data)
#define __fp4_e1m2x2_STORAGE(value) ((value).data)
#define __fp8_e8m0_STORAGE(value) ((value).data)
#define __fp4_hif4x2_STORAGE(value) ((value).data)
#define __int4x2_STORAGE(value) ((value).data)
#define __uint4x2_STORAGE(value) ((value).data)
#define __fp16x2_STORAGE(value) ((value).data)
#define __bf16x2_STORAGE(value) ((value).data)
#define __uint16x2_STORAGE(value) ((value).data)
#define __int16x2_STORAGE(value) ((value).data)
#define __fp8_e4m3x4_STORAGE(value) ((value).data)
#define __fp8_e5m2x4_STORAGE(value) ((value).data)
#define __uint8x4_STORAGE(value) ((value).data)
#define __int8x4_STORAGE(value) ((value).data)
#define __fp8_e6m2x2_STORAGE(value) ((value).data)
#define __fp8_e4m3x2_STORAGE(value) ((value).data)
#define __fp8_e5m2x2_STORAGE(value) ((value).data)

#endif
