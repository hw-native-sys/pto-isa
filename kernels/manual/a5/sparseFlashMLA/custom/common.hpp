/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef SPARSE_FLASH_MLA_CUSTOM_COMMON_HPP_
#define SPARSE_FLASH_MLA_CUSTOM_COMMON_HPP_

#include "../flash_mla_common.h"

namespace flash_mla_bf16 {
#if defined(__CCE_AICORE__)
namespace custom {
using RawKeyTile = Tile<TileType::Vec, uint8_t, K_CHUNK, RAW_STRIDE>;
// Each slice uses K_CHUNK / 2 columns of the batch's offset and control rows.
using PairMetadataTile = Tile<TileType::Vec, uint64_t, 2, PAIR_PITCH, BLayout::RowMajor, 2, K_CHUNK / 2>;
static_assert(LAST_PAIR_OFFSET + PairMetadataTile::StorageBytes <= INDEX_SLOT_STRIDE);
using PairControlTile = Tile<TileType::Vec, uint8_t, 1, K_CHUNK / 2 * sizeof(uint64_t)>;
using RowStateTile = Tile<TileType::Vec, float, 1, AIV_M>;
using IndexMaskTile = Tile<TileType::Vec, float, 1, N>;
using SoftMaxScratchTile = Tile<TileType::Vec, float, 1, 128>;

} // namespace custom
#endif // __CCE_AICORE__
} // namespace flash_mla_bf16
#endif // SPARSE_FLASH_MLA_CUSTOM_COMMON_HPP_
