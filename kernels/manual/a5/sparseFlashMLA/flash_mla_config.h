/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#ifndef FLASH_MLA_CONFIG_H_
#define FLASH_MLA_CONFIG_H_

#include <cstdint>

namespace flash_mla_bf16 {
// Logical work and ring depths shared by the job cursor and both compute
// engines. Cache record encoding and physical addresses belong to the layout.
constexpr uint32_t M = 64;
constexpr uint32_t D = 512;
constexpr uint32_t N = 128;
#ifdef FLASH_MLA_TILE_N
static_assert(FLASH_MLA_TILE_N == N, "The score and probability VFs require N128");
#endif
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t KV_BUFFER_NUM = 3;
constexpr uint32_t JOB_STATE_NUM = 2;
constexpr uint32_t INDEX_BUFFER_NUM = 3;
constexpr uint32_t INDEX_TOKENS = 256;
constexpr uint32_t INDEX_BATCH_TILES = INDEX_TOKENS / N;
static_assert(INDEX_TOKENS % N == 0 && INDEX_BATCH_TILES > 0);
} // namespace flash_mla_bf16
#endif // FLASH_MLA_CONFIG_H_
