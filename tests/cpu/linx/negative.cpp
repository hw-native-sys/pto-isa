/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <common/pto_tileop.hpp>
using namespace pto;
using V = Tile<Location::Vec, float, 1, 32>;
using I = Tile<Location::Vec, uint32_t, 1, 32>;
void rejected(V& v, I& i, float* ptr)
{
#if LINX_NEGATIVE == 1
    TADD(reinterpret_tile<uint32_t>(v), i, i);
#elif LINX_NEGATIVE == 2
    TADD(v, TileWriter<V>{}, v);
#elif LINX_NEGATIVE == 3
    TileReader<V> dangling(V{});
#elif LINX_NEGATIVE == 4
    global_tensor<const float, RowMajor<1, 32> > memory(ptr);
    TSTORE(memory, v);
#elif LINX_NEGATIVE == 5
    auto wrong = reinterpret_tile<uint64_t>(v);
#elif LINX_NEGATIVE == 6
    TSEL(v, i, v, v);
#elif LINX_NEGATIVE == 7
    TLOAD(i, global_tensor<float, RowMajor<1, 32> >(ptr));
#elif LINX_NEGATIVE == 8
    TADD(v, V{}, v);
#elif LINX_NEGATIVE == 9
    TileWriter<V> writer;
    TileReader reader(writer);
#endif
}
