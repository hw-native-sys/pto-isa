/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <pto/pto-inst.hpp>
using namespace pto;
template <typename T, int R, int C>
using Mem = global_tensor<T, RowMajor<R, C>>;
void weights(float* input, float* output)
{
    using S = SharedMatrixRight<float, 8, 8>;
    SharedTile<S> shared;
    S local;
    Mem<float, 8, 3> src(input);
    Mem<float, 8, 8> out(output);
    TLOAD<OHWI2NK, 8>(shared, src, make_weight_tload_params(3, 8, 1, 1));
    TMOV(local, shared);
    TSTORE(out, local);
}
void weightsMatmul(float* input, float* weight, float* output)
{
    using A = SharedMatrixLeft<float, 64, 8>;
    using B = SharedMatrixRight<float, 8, 8>;
    using D = CubeAccumulatorM16<float, 16, 8>;
    Mem<float, 64, 8> src(input);
    Mem<float, 8, 3> w(weight);
    D dst;
    SharedTile<A> a;
    SharedTile<B> b;
    TLOAD<8>(a, src);
    TLOAD<OIHW2NK, 8>(b, w, make_weight_tload_params(3, 8, 1, 1));
    TMATMUL(dst, a, b);
    Mem<float, 16, 8> out(output + get_thread_idx() * 128);
    TSTORE(out, dst);
}
#if defined(__CPU_SIM) && !defined(LINX_TEST_KERNEL_ONLY)
#include <array>
#include <iostream>
#include <stdexcept>
static void check(bool value, const char* message)
{
    if (!value)
        throw std::runtime_error(message);
}
int main()
{
    std::array<float, 512> input{}, out{};
    std::array<float, 24> weight{};
    for (unsigned r = 0; r < 64; ++r)
        for (unsigned k = 0; k < 3; ++k)
            input[r * 8 + k] = float((r * 3 + k) % 13) - 6;
    for (unsigned i = 0; i < weight.size(); ++i)
        weight[i] = float(i % 7) - 3;
    weights(weight.data(), out.data());
    for (unsigned r = 0; r < 8; ++r)
        for (unsigned c = 0; c < 8; ++c)
            check(out[r * 8 + c] == (c < 3 ? weight[r * 3 + c] : 0), "weight TLOAD NK packing");
    linx_cpu::runCore([&] { weightsMatmul(input.data(), weight.data(), out.data()); });
    for (unsigned r = 0; r < 64; ++r)
        for (unsigned n = 0; n < 8; ++n) {
            float sum = 0;
            for (unsigned k = 0; k < 3; ++k)
                sum += input[r * 8 + k] * weight[n * 3 + k];
            check(out[r * 8 + n] == sum, "Shared load/weight to matrix pipeline");
        }
    std::cout << "Linx weight and Shared matrix execution checks passed\n";
}
#endif
