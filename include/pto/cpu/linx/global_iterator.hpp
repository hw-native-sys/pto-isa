/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_CPU_LINX_GLOBAL_ITERATOR_HPP
#define PTO_CPU_LINX_GLOBAL_ITERATOR_HPP

#include "pto/cpu/linx/pto_tile.hpp"

namespace pto {
PTO_CPU_TARGET_NAMESPACE_BEGIN

template <typename glb_tensor, is_tile_data_v tl_tensor>
struct global_iterator {
    using DType = typename glb_tensor::DType;
    global_iterator(DType* data) : data_(data) {}

    /*2D*/
    static_assert(
        glb_tensor::staticStride[0] == 1 && glb_tensor::staticStride[1] == 1 &&
        "global_iterator can only be use in 2D global_tensor");
    auto operator()(int i, int j)
    {
        using shape = Shape<1, 1, 1, tl_tensor::Rows, tl_tensor::Cols>;
        using stride =
            Stride<1, 1, glb_tensor::RowStride * glb_tensor::ColStride, glb_tensor::RowStride, glb_tensor::ColStride>;

        using new_tile = std::conditional_t<
            glb_tensor::isRowMajor, GlobalTensor<DType, shape, stride, Layout::ND>,
            GlobalTensor<DType, shape, stride, Layout::DN>>;

        // Strides count logical lanes. Packed rows/columns restart at a byte
        // boundary; rounding the whole linear offset would lose that boundary
        // for an odd packed row pitch.
        constexpr size_t Bits = pto::tile_element_bits_v<DType>;
        constexpr size_t RowPitchBytes = (glb_tensor::RowStride * Bits + 7) / 8;
        constexpr size_t ColPitchBytes = (glb_tensor::ColStride * Bits + 7) / 8;
        static_assert(
            Bits >= 8 || (glb_tensor::isRowMajor ? tl_tensor::Cols * glb_tensor::ColStride :
                                                   tl_tensor::Rows * glb_tensor::RowStride) *
                                 Bits % 8 ==
                             0,
            "packed global_iterator parts must begin at byte boundaries");
        const size_t offset_bytes = glb_tensor::isRowMajor ?
                                        size_t(i) * tl_tensor::Rows * RowPitchBytes +
                                            size_t(j) * tl_tensor::Cols * glb_tensor::ColStride * Bits / 8 :
                                        size_t(i) * tl_tensor::Rows * glb_tensor::RowStride * Bits / 8 +
                                            size_t(j) * tl_tensor::Cols * ColPitchBytes;
        new_tile tile(data_ + offset_bytes / sizeof(DType));
        return tile;
    };

private:
    DType* data_;
};

PTO_CPU_TARGET_NAMESPACE_END
} // namespace pto
#endif
