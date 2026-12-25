/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <cstdint>
#include <type_traits>

#include <gtest/gtest.h>

#include <pto/pto-inst.hpp>
#include <pto/costmodel/lightweight_costmodel.hpp>

#include "a5_cost_check.hpp"

namespace {

using namespace ::pto::mocker::lightweight;

struct DTypeFitCase {
    PtoOpcode op;
    DType dtype;
    const char* name;
    int64_t rows;
    int64_t cols;
    double profilingCycles;
};

TEST(A5DTypeExpansionFit, WorstMeasuredCasePerOpDType)
{
    constexpr double kRequiredPrecision = 0.90;
    constexpr DTypeFitCase kCases[] = {
        {PtoOpcode::TABS, DType::Int16, "TABS/int16", 16, 64, 114},
        {PtoOpcode::TABS, DType::Int32, "TABS/int32", 1, 512, 44},
        {PtoOpcode::TABS, DType::Int8, "TABS/int8", 8, 128, 66},
        {PtoOpcode::TADD, DType::BFloat16, "TADD/bf16", 1, 256, 39},
        {PtoOpcode::TADD, DType::Int16, "TADD/int16", 1, 256, 39},
        {PtoOpcode::TADD, DType::Int32, "TADD/int32", 24, 256, 234},
        {PtoOpcode::TADD, DType::Int8, "TADD/int8", 1, 512, 39},
        {PtoOpcode::TADD, DType::Uint16, "TADD/uint16", 24, 256, 186},
        {PtoOpcode::TADD, DType::Uint32, "TADD/uint32", 24, 256, 234},
        {PtoOpcode::TADD, DType::Uint8, "TADD/uint8", 1, 256, 38},
        {PtoOpcode::TADDS, DType::BFloat16, "TADDS/bf16", 1, 256, 38},
        {PtoOpcode::TADDS, DType::Float, "TADDS/fp32", 24, 256, 210},
        {PtoOpcode::TADDS, DType::Int16, "TADDS/int16", 1, 256, 38},
        {PtoOpcode::TADDS, DType::Int32, "TADDS/int32", 1, 256, 40.2},
        {PtoOpcode::TADDS, DType::Int8, "TADDS/int8", 8, 128, 66},
        {PtoOpcode::TADDS, DType::Uint16, "TADDS/uint16", 24, 256, 186},
        {PtoOpcode::TADDS, DType::Uint32, "TADDS/uint32", 24, 256, 210},
        {PtoOpcode::TADDS, DType::Uint8, "TADDS/uint8", 8, 128, 66},
        {PtoOpcode::TAXPY, DType::Float, "TAXPY/fp32", 1, 512, 47},
        {PtoOpcode::TCOLARGMAX, DType::BFloat16, "TCOLARGMAX/bf16", 1, 512, 52},
        {PtoOpcode::TCOLARGMAX, DType::Float, "TCOLARGMAX/fp32", 32, 256, 472},
        {PtoOpcode::TCOLARGMAX, DType::Int16, "TCOLARGMAX/int16", 1, 512, 52},
        {PtoOpcode::TCOLARGMAX, DType::Int32, "TCOLARGMAX/int32", 1, 512, 58},
        {PtoOpcode::TCOLARGMAX, DType::Int8, "TCOLARGMAX/int8", 1, 512, 62},
        {PtoOpcode::TCOLARGMAX, DType::Uint16, "TCOLARGMAX/uint16", 128, 64, 578},
        {PtoOpcode::TCOLARGMAX, DType::Uint32, "TCOLARGMAX/uint32", 1, 64, 34},
        {PtoOpcode::TCOLARGMAX, DType::Uint8, "TCOLARGMAX/uint8", 1, 512, 62},
        {PtoOpcode::TCOLARGMIN, DType::BFloat16, "TCOLARGMIN/bf16", 1, 64, 46},
        {PtoOpcode::TCOLARGMIN, DType::Float, "TCOLARGMIN/fp32", 128, 64, 558.5},
        {PtoOpcode::TCOLARGMIN, DType::Int16, "TCOLARGMIN/int16", 1, 512, 52},
        {PtoOpcode::TCOLARGMIN, DType::Int32, "TCOLARGMIN/int32", 1, 64, 34},
        {PtoOpcode::TCOLARGMIN, DType::Int8, "TCOLARGMIN/int8", 1, 512, 62},
        {PtoOpcode::TCOLARGMIN, DType::Uint16, "TCOLARGMIN/uint16", 8, 256, 96},
        {PtoOpcode::TCOLARGMIN, DType::Uint32, "TCOLARGMIN/uint32", 1, 64, 34},
        {PtoOpcode::TCOLARGMIN, DType::Uint8, "TCOLARGMIN/uint8", 1, 512, 62},
        {PtoOpcode::TCOLMAX, DType::BFloat16, "TCOLMAX/bf16", 8, 256, 53.2},
        {PtoOpcode::TCOLMAX, DType::Float, "TCOLMAX/fp32", 1, 64, 34.5},
        {PtoOpcode::TCOLMAX, DType::Int16, "TCOLMAX/int16", 8, 256, 53},
        {PtoOpcode::TCOLMAX, DType::Int32, "TCOLMAX/int32", 1, 64, 34},
        {PtoOpcode::TCOLMAX, DType::Int8, "TCOLMAX/int8", 8, 256, 45},
        {PtoOpcode::TCOLMAX, DType::Uint16, "TCOLMAX/uint16", 8, 256, 53},
        {PtoOpcode::TCOLMAX, DType::Uint32, "TCOLMAX/uint32", 1, 64, 34},
        {PtoOpcode::TCOLMAX, DType::Uint8, "TCOLMAX/uint8", 1, 512, 35},
        {PtoOpcode::TCOLMIN, DType::BFloat16, "TCOLMIN/bf16", 8, 256, 53},
        {PtoOpcode::TCOLMIN, DType::Float, "TCOLMIN/fp32", 1, 64, 34.3},
        {PtoOpcode::TCOLMIN, DType::Int16, "TCOLMIN/int16", 8, 256, 53},
        {PtoOpcode::TCOLMIN, DType::Int32, "TCOLMIN/int32", 1, 64, 34},
        {PtoOpcode::TCOLMIN, DType::Int8, "TCOLMIN/int8", 1, 512, 35},
        {PtoOpcode::TCOLMIN, DType::Uint16, "TCOLMIN/uint16", 8, 256, 53},
        {PtoOpcode::TCOLMIN, DType::Uint32, "TCOLMIN/uint32", 1, 64, 34},
        {PtoOpcode::TCOLMIN, DType::Uint8, "TCOLMIN/uint8", 1, 512, 35},
        {PtoOpcode::TCOLPROD, DType::BFloat16, "TCOLPROD/bf16", 8, 256, 100},
        {PtoOpcode::TCOLPROD, DType::Float, "TCOLPROD/fp32", 128, 64, 295},
        {PtoOpcode::TCOLPROD, DType::Int16, "TCOLPROD/int16", 8, 256, 65},
        {PtoOpcode::TCOLPROD, DType::Int32, "TCOLPROD/int32", 16, 512, 182},
        {PtoOpcode::TCOLPROD, DType::Uint16, "TCOLPROD/uint16", 8, 256, 65},
        {PtoOpcode::TCOLPROD, DType::Uint32, "TCOLPROD/uint32", 16, 512, 182},
        {PtoOpcode::TCOLSUM, DType::BFloat16, "TCOLSUM/bf16", 1, 512, 80.2},
        {PtoOpcode::TCOLSUM, DType::Float, "TCOLSUM/fp32", 1, 512, 41},
        {PtoOpcode::TCOLSUM, DType::Int16, "TCOLSUM/int16", 8, 256, 58},
        {PtoOpcode::TCOLSUM, DType::Int32, "TCOLSUM/int32", 128, 64, 180},
        {PtoOpcode::TCOLSUM, DType::Int8, "TCOLSUM/int8", 16, 512, 74},
        {PtoOpcode::TCOLSUM, DType::Uint16, "TCOLSUM/uint16", 8, 256, 58},
        {PtoOpcode::TCOLSUM, DType::Uint32, "TCOLSUM/uint32", 8, 256, 76},
        {PtoOpcode::TCOLSUM, DType::Uint8, "TCOLSUM/uint8", 1, 512, 35.2},
        {PtoOpcode::TDIV, DType::Float, "TDIV/fp32", 1, 64, 48},
        {PtoOpcode::TDIV, DType::Int16, "TDIV/int16", 1, 256, 137},
        {PtoOpcode::TDIV, DType::Int32, "TDIV/int32", 1, 96, 161},
        {PtoOpcode::TDIV, DType::Uint16, "TDIV/uint16", 24, 256, 1244},
        {PtoOpcode::TDIV, DType::Uint32, "TDIV/uint32", 1, 64, 141},
        {PtoOpcode::TDIVS, DType::Int16, "TDIVS/int16", 8, 128, 25919.2},
        {PtoOpcode::TDIVS, DType::Int32, "TDIVS/int32", 1, 64, 1742.2},
        {PtoOpcode::TDIVS, DType::Uint16, "TDIVS/uint16", 1, 512, 11278.3},
        {PtoOpcode::TDIVS, DType::Uint32, "TDIVS/uint32", 1, 512, 11277.3},
        {PtoOpcode::TFMOD, DType::Half, "TFMOD/fp16", 1, 512, 88},
        {PtoOpcode::TFMOD, DType::Int16, "TFMOD/int16", 8, 128, 382},
        {PtoOpcode::TFMOD, DType::Int32, "TFMOD/int32", 1, 96, 173},
        {PtoOpcode::TFMOD, DType::Uint16, "TFMOD/uint16", 3, 96, 134.5},
        {PtoOpcode::TFMOD, DType::Uint32, "TFMOD/uint32", 1, 512, 401.5},
        {PtoOpcode::TFMODS, DType::Half, "TFMODS/fp16", 1, 512, 87},
        {PtoOpcode::TFMODS, DType::Int16, "TFMODS/int16", 16, 256, 1299},
        {PtoOpcode::TFMODS, DType::Int32, "TFMODS/int32", 3, 96, 337},
        {PtoOpcode::TFMODS, DType::Uint16, "TFMODS/uint16", 8, 128, 293},
        {PtoOpcode::TFMODS, DType::Uint32, "TFMODS/uint32", 24, 256, 3964.5},
        {PtoOpcode::TLOG, DType::Float, "TLOG/fp32", 24, 256, 237},
        {PtoOpcode::TLRELU, DType::Float, "TLRELU/fp32", 8, 128, 74},
        {PtoOpcode::TMADD, DType::Float, "TMADD/fp32", 24, 256, 310},
        {PtoOpcode::TMAX, DType::BFloat16, "TMAX/bf16", 1, 256, 38},
        {PtoOpcode::TMAX, DType::Float, "TMAX/fp32", 8, 128, 74},
        {PtoOpcode::TMAX, DType::Int16, "TMAX/int16", 1, 256, 38},
        {PtoOpcode::TMAX, DType::Int32, "TMAX/int32", 8, 128, 74},
        {PtoOpcode::TMAX, DType::Int8, "TMAX/int8", 8, 128, 66},
        {PtoOpcode::TMAX, DType::Uint16, "TMAX/uint16", 24, 256, 186},
        {PtoOpcode::TMAX, DType::Uint32, "TMAX/uint32", 8, 128, 74},
        {PtoOpcode::TMAX, DType::Uint8, "TMAX/uint8", 8, 128, 66},
        {PtoOpcode::TMAXS, DType::BFloat16, "TMAXS/bf16", 1, 256, 37},
        {PtoOpcode::TMAXS, DType::Float, "TMAXS/fp32", 24, 256, 210},
        {PtoOpcode::TMAXS, DType::Int16, "TMAXS/int16", 1, 256, 37},
        {PtoOpcode::TMAXS, DType::Int32, "TMAXS/int32", 24, 256, 210},
        {PtoOpcode::TMAXS, DType::Int8, "TMAXS/int8", 8, 128, 66},
        {PtoOpcode::TMAXS, DType::Uint16, "TMAXS/uint16", 24, 256, 186},
        {PtoOpcode::TMAXS, DType::Uint32, "TMAXS/uint32", 24, 256, 210},
        {PtoOpcode::TMAXS, DType::Uint8, "TMAXS/uint8", 8, 128, 66},
        {PtoOpcode::TMIN, DType::BFloat16, "TMIN/bf16", 1, 256, 38},
        {PtoOpcode::TMIN, DType::Float, "TMIN/fp32", 8, 128, 74},
        {PtoOpcode::TMIN, DType::Int16, "TMIN/int16", 1, 256, 38},
        {PtoOpcode::TMIN, DType::Int32, "TMIN/int32", 8, 128, 74},
        {PtoOpcode::TMIN, DType::Int8, "TMIN/int8", 8, 128, 66},
        {PtoOpcode::TMIN, DType::Uint16, "TMIN/uint16", 24, 256, 186},
        {PtoOpcode::TMIN, DType::Uint32, "TMIN/uint32", 8, 128, 74},
        {PtoOpcode::TMIN, DType::Uint8, "TMIN/uint8", 8, 128, 66},
        {PtoOpcode::TMINS, DType::BFloat16, "TMINS/bf16", 1, 512, 39},
        {PtoOpcode::TMINS, DType::Int16, "TMINS/int16", 1, 512, 39},
        {PtoOpcode::TMINS, DType::Int32, "TMINS/int32", 1, 64, 36},
        {PtoOpcode::TMINS, DType::Int8, "TMINS/int8", 1, 512, 37},
        {PtoOpcode::TMINS, DType::Uint16, "TMINS/uint16", 24, 256, 186},
        {PtoOpcode::TMINS, DType::Uint32, "TMINS/uint32", 24, 256, 210},
        {PtoOpcode::TMINS, DType::Uint8, "TMINS/uint8", 1, 512, 37},
        {PtoOpcode::TMRGSORT, DType::Float, "TMRGSORT/fp32", 1, 2048, 563},
        {PtoOpcode::TMUL, DType::BFloat16, "TMUL/bf16", 1, 512, 42},
        {PtoOpcode::TMUL, DType::Int16, "TMUL/int16", 1, 512, 42},
        {PtoOpcode::TMUL, DType::Int32, "TMUL/int32", 24, 256, 234},
        {PtoOpcode::TMUL, DType::Uint16, "TMUL/uint16", 24, 256, 186},
        {PtoOpcode::TMUL, DType::Uint32, "TMUL/uint32", 24, 256, 234},
        {PtoOpcode::TMULA, DType::Float, "TMULA/fp32", 24, 256, 310},
        {PtoOpcode::TMULS, DType::BFloat16, "TMULS/bf16", 24, 256, 186},
        {PtoOpcode::TMULS, DType::Float, "TMULS/fp32", 8, 128, 74},
        {PtoOpcode::TMULS, DType::Int16, "TMULS/int16", 1, 256, 39},
        {PtoOpcode::TMULS, DType::Int32, "TMULS/int32", 8, 128, 74},
        {PtoOpcode::TMULS, DType::Uint16, "TMULS/uint16", 24, 256, 186},
        {PtoOpcode::TMULS, DType::Uint32, "TMULS/uint32", 8, 128, 74},
        {PtoOpcode::TNEG, DType::BFloat16, "TNEG/bf16", 1, 512, 43},
        {PtoOpcode::TNEG, DType::Int16, "TNEG/int16", 1, 512, 41},
        {PtoOpcode::TNEG, DType::Int32, "TNEG/int32", 1, 64, 38},
        {PtoOpcode::TNEG, DType::Uint16, "TNEG/uint16", 24, 256, 186},
        {PtoOpcode::TNEG, DType::Uint32, "TNEG/uint32", 8, 128, 74},
        {PtoOpcode::TPOW, DType::Half, "TPOW/fp16", 1, 64, 94.5},
        {PtoOpcode::TPOW, DType::Int16, "TPOW/int16", 1, 512, 375},
        {PtoOpcode::TPOW, DType::Int32, "TPOW/int32", 1, 96, 422},
        {PtoOpcode::TPOW, DType::Int8, "TPOW/int8", 1, 96, 161},
        {PtoOpcode::TPOW, DType::Uint16, "TPOW/uint16", 1, 64, 148},
        {PtoOpcode::TPOW, DType::Uint32, "TPOW/uint32", 1, 64, 269.5},
        {PtoOpcode::TPOW, DType::Uint8, "TPOW/uint8", 1, 96, 158.5},
        {PtoOpcode::TPOWS, DType::Half, "TPOWS/fp16", 1, 96, 111},
        {PtoOpcode::TPOWS, DType::Int16, "TPOWS/int16", 1, 64, 153},
        {PtoOpcode::TPOWS, DType::Int32, "TPOWS/int32", 3, 96, 888},
        {PtoOpcode::TPOWS, DType::Int8, "TPOWS/int8", 1, 512, 385},
        {PtoOpcode::TPOWS, DType::Uint16, "TPOWS/uint16", 1, 64, 151},
        {PtoOpcode::TPOWS, DType::Uint32, "TPOWS/uint32", 1, 512, 1266.5},
        {PtoOpcode::TPOWS, DType::Uint8, "TPOWS/uint8", 8, 128, 662},
        {PtoOpcode::TPRELU, DType::Float, "TPRELU/fp32", 24, 256, 234},
        {PtoOpcode::TRELU, DType::Float, "TRELU/fp32", 24, 256, 210},
        {PtoOpcode::TRELU, DType::Int32, "TRELU/int32", 24, 256, 210},
        {PtoOpcode::TREM, DType::Half, "TREM/fp16", 1, 512, 101},
        {PtoOpcode::TREM, DType::Int16, "TREM/int16", 8, 128, 426},
        {PtoOpcode::TREM, DType::Int32, "TREM/int32", 3, 96, 364},
        {PtoOpcode::TREM, DType::Uint16, "TREM/uint16", 1, 512, 163},
        {PtoOpcode::TREM, DType::Uint32, "TREM/uint32", 1, 96, 148},
        {PtoOpcode::TREMS, DType::Half, "TREMS/fp16", 24, 256, 540},
        {PtoOpcode::TREMS, DType::Int16, "TREMS/int16", 1, 512, 254},
        {PtoOpcode::TREMS, DType::Int32, "TREMS/int32", 3, 96, 368},
        {PtoOpcode::TREMS, DType::Uint16, "TREMS/uint16", 24, 256, 1199},
        {PtoOpcode::TREMS, DType::Uint32, "TREMS/uint32", 24, 256, 3337.5},
        {PtoOpcode::TROWARGMAX, DType::Float, "TROWARGMAX/fp32", 1, 512, 164.0},
        {PtoOpcode::TROWARGMAX, DType::Int16, "TROWARGMAX/int16", 1, 512, 78},
        {PtoOpcode::TROWARGMAX, DType::Int32, "TROWARGMAX/int32", 1, 64, 61},
        {PtoOpcode::TROWARGMAX, DType::Uint16, "TROWARGMAX/uint16", 1, 512, 78},
        {PtoOpcode::TROWARGMAX, DType::Uint32, "TROWARGMAX/uint32", 1, 512, 111},
        {PtoOpcode::TROWARGMIN, DType::Float, "TROWARGMIN/fp32", 128, 64, 1734.0},
        {PtoOpcode::TROWARGMIN, DType::Int16, "TROWARGMIN/int16", 8, 256, 157},
        {PtoOpcode::TROWARGMIN, DType::Int32, "TROWARGMIN/int32", 1, 512, 111},
        {PtoOpcode::TROWARGMIN, DType::Uint16, "TROWARGMIN/uint16", 1, 512, 78},
        {PtoOpcode::TROWARGMIN, DType::Uint32, "TROWARGMIN/uint32", 1, 64, 61},
        {PtoOpcode::TROWMAX, DType::Float, "TROWMAX/fp32", 16, 512, 354},
        {PtoOpcode::TROWMAX, DType::Int16, "TROWMAX/int16", 8, 256, 97},
        {PtoOpcode::TROWMAX, DType::Int32, "TROWMAX/int32", 16, 256, 192},
        {PtoOpcode::TROWMAX, DType::Int8, "TROWMAX/int8", 8, 256, 115},
        {PtoOpcode::TROWMAX, DType::Uint16, "TROWMAX/uint16", 1, 64, 50},
        {PtoOpcode::TROWMAX, DType::Uint32, "TROWMAX/uint32", 8, 256, 116},
        {PtoOpcode::TROWMAX, DType::Uint8, "TROWMAX/uint8", 1, 64, 61},
        {PtoOpcode::TROWMIN, DType::Float, "TROWMIN/fp32", 32, 256, 347},
        {PtoOpcode::TROWMIN, DType::Int16, "TROWMIN/int16", 1, 512, 56},
        {PtoOpcode::TROWMIN, DType::Int32, "TROWMIN/int32", 128, 64, 786},
        {PtoOpcode::TROWMIN, DType::Int8, "TROWMIN/int8", 16, 512, 332},
        {PtoOpcode::TROWMIN, DType::Uint16, "TROWMIN/uint16", 8, 256, 99},
        {PtoOpcode::TROWMIN, DType::Uint32, "TROWMIN/uint32", 8, 256, 116},
        {PtoOpcode::TROWMIN, DType::Uint8, "TROWMIN/uint8", 1, 64, 61},
        {PtoOpcode::TROWPROD, DType::Float, "TROWPROD/fp32", 16, 512, 722},
        {PtoOpcode::TROWPROD, DType::Int16, "TROWPROD/int16", 1, 64, 138.2},
        {PtoOpcode::TROWPROD, DType::Int32, "TROWPROD/int32", 1, 64, 124},
        {PtoOpcode::TROWSUM, DType::Float, "TROWSUM/fp32", 8, 256, 125},
        {PtoOpcode::TROWSUM, DType::Int16, "TROWSUM/int16", 1, 512, 80},
        {PtoOpcode::TROWSUM, DType::Int32, "TROWSUM/int32", 16, 512, 409},
        {PtoOpcode::TROWSUM, DType::Uint16, "TROWSUM/uint16", 128, 64, 1231},
        {PtoOpcode::TROWSUM, DType::Uint32, "TROWSUM/uint32", 8, 256, 134},
        {PtoOpcode::TSORT32, DType::Float, "TSORT32/fp32", 24, 256, 3888.0},
        {PtoOpcode::TSUB, DType::BFloat16, "TSUB/bf16", 1, 512, 41},
        {PtoOpcode::TSUB, DType::Int16, "TSUB/int16", 1, 512, 41},
        {PtoOpcode::TSUB, DType::Int32, "TSUB/int32", 24, 256, 234},
        {PtoOpcode::TSUB, DType::Int8, "TSUB/int8", 1, 512, 39},
        {PtoOpcode::TSUB, DType::Uint16, "TSUB/uint16", 24, 256, 186},
        {PtoOpcode::TSUB, DType::Uint32, "TSUB/uint32", 24, 256, 234},
        {PtoOpcode::TSUB, DType::Uint8, "TSUB/uint8", 1, 512, 39},
        {PtoOpcode::TSUBS, DType::BFloat16, "TSUBS/bf16", 1, 256, 38},
        {PtoOpcode::TSUBS, DType::Float, "TSUBS/fp32", 24, 256, 210},
        {PtoOpcode::TSUBS, DType::Int16, "TSUBS/int16", 1, 256, 38},
        {PtoOpcode::TSUBS, DType::Int32, "TSUBS/int32", 24, 256, 210},
        {PtoOpcode::TSUBS, DType::Int8, "TSUBS/int8", 8, 128, 66},
        {PtoOpcode::TSUBS, DType::Uint16, "TSUBS/uint16", 24, 256, 186},
        {PtoOpcode::TSUBS, DType::Uint32, "TSUBS/uint32", 24, 256, 210},
        {PtoOpcode::TSUBS, DType::Uint8, "TSUBS/uint8", 8, 128, 66},
    };
    for (const auto& testCase : kCases) {
        pto::test::ExpectA5CycleNear(
            testCase.name,
            CostModelInput{
                .op = testCase.op,
                .dtype = testCase.dtype,
                .rows = testCase.rows,
                .cols = testCase.cols,
                .arch = CostModelArch::A5},
            testCase.profilingCycles, kRequiredPrecision);
    }
}

template <typename T, DType ModelType, int Rows = 16, int Cols = 64>
void CheckA5PublicBinaryAndUnaryOps()
{
    using Vec = pto::Tile<pto::TileType::Vec, T, Rows, Cols, pto::BLayout::RowMajor, Rows, Cols>;
    Vec dst;
    Vec src0;
    Vec src1;
    pto::TASSIGN(dst, 0);
    pto::TASSIGN(src0, 4096);
    pto::TASSIGN(src1, 8192);
    const CostModelInput addInput{
        .op = PtoOpcode::TADD,
        .dtype = ModelType,
        .rows = Rows,
        .cols = Cols,
        .arch = CostModelArch::A5,
        .valid_rows = Rows,
        .valid_cols = Cols,
        .a5_shape_path = A5ShapePathHint::Path1D,
    };
    const uint64_t expectedAdd = static_cast<uint64_t>(EstimateCycles(addInput).cycles);
    ASSERT_GT(expectedAdd, 0U);
    pto::TADD(dst, src0, src1);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), expectedAdd);

    if constexpr (std::is_signed_v<T> && std::is_integral_v<T>) {
        CostModelInput absInput = addInput;
        absInput.op = PtoOpcode::TABS;
        const uint64_t expectedAbs = static_cast<uint64_t>(EstimateCycles(absInput).cycles);
        ASSERT_GT(expectedAbs, 0U);
        pto::TABS(dst, src0);
        EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), expectedAbs);
    }
}

template <typename T, DType ModelType>
void CheckA5PublicColArgMax()
{
    constexpr int kRows = 16;
    constexpr int kCols = 64;
    using Src = pto::Tile<pto::TileType::Vec, T, kRows, kCols, pto::BLayout::RowMajor, kRows, kCols>;
    using Dst = pto::Tile<pto::TileType::Vec, int32_t, 1, kCols, pto::BLayout::RowMajor, 1, kCols>;
    Src src;
    Src tmp;
    Dst dst;
    pto::TASSIGN(src, 0);
    pto::TASSIGN(tmp, 4096);
    pto::TASSIGN(dst, 8192);
    const CostModelInput input{
        .op = PtoOpcode::TCOLARGMAX,
        .dtype = ModelType,
        .rows = kRows,
        .cols = kCols,
        .arch = CostModelArch::A5,
        .valid_rows = kRows,
        .valid_cols = kCols,
        .a5_shape_path = A5ShapePathHint::Path1D,
    };
    const uint64_t expected = static_cast<uint64_t>(EstimateCycles(input).cycles);
    ASSERT_GT(expected, 0U);
    pto::TCOLARGMAX(dst, src, tmp);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), expected);
}

TEST(A5DTypeExpansionFit, PublicApiA5OnlyVectorAndMatrixFormsCompileAndRoute)
{
    auto& ctx = pto::perf_sim::GetCostModelCtx();
    const auto saved = ctx;
    ctx.npu_arch = pto::perf_sim::kAscend950Arch;

    CheckA5PublicBinaryAndUnaryOps<uint16_t, DType::Uint16>();
    CheckA5PublicBinaryAndUnaryOps<uint32_t, DType::Uint32>();
    CheckA5PublicBinaryAndUnaryOps<int8_t, DType::Int8>();
    CheckA5PublicBinaryAndUnaryOps<uint8_t, DType::Uint8>();
    CheckA5PublicBinaryAndUnaryOps<int16_t, DType::Int16>();
    CheckA5PublicBinaryAndUnaryOps<int32_t, DType::Int32>();
    if constexpr (!std::is_same_v<bfloat16_t, half>) {
        CheckA5PublicBinaryAndUnaryOps<bfloat16_t, DType::BFloat16>();
        CheckA5PublicColArgMax<bfloat16_t, DType::BFloat16>();
    }
    CheckA5PublicColArgMax<int8_t, DType::Int8>();
    CheckA5PublicColArgMax<uint8_t, DType::Uint8>();
    CheckA5PublicColArgMax<int16_t, DType::Int16>();
    CheckA5PublicColArgMax<int32_t, DType::Int32>();

    // Compile-and-route checks for A5-only vector/slice/matrix guards.
    using ByteDyn = pto::Tile<pto::TileType::Vec, int8_t, 8, 64, pto::BLayout::RowMajor, -1, -1>;
    using ByteLarge = pto::Tile<pto::TileType::Vec, int8_t, 9, 96, pto::BLayout::RowMajor, -1, -1>;
    using MaskTile = pto::Tile<pto::TileType::Vec, uint8_t, 8, 64, pto::BLayout::RowMajor, -1, -1>;
    ByteDyn small(8, 64);
    ByteDyn smallB(8, 64);
    ByteLarge large(9, 96);
    MaskTile mask(8, 64);
    pto::TEXTRACT(small, large, 1, 32);
    pto::TINSERT(large, small, 1, 32);
    pto::TCMP(mask, small, smallB, pto::CmpMode::EQ);
    pto::TTRI<ByteDyn, 0>(small, 0);

    using LeftFp8 =
        pto::Tile<pto::TileType::Left, float8_e4m3_t, 32, 128, pto::BLayout::ColMajor, -1, -1, pto::SLayout::RowMajor>;
    using RightFp8 =
        pto::Tile<pto::TileType::Right, float8_e5m2_t, 128, 32, pto::BLayout::RowMajor, -1, -1, pto::SLayout::ColMajor>;
    using AccF32 = pto::Tile<pto::TileType::Acc, float, 32, 32, pto::BLayout::ColMajor, -1, -1, pto::SLayout::RowMajor>;
    LeftFp8 matA(32, 128);
    RightFp8 matB(128, 32);
    AccF32 matC(32, 32);
    pto::TMATMUL(matC, matA, matB);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);
    pto::TMATMUL<pto::AccPhase::Final>(matC, matA, matB);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);

    ctx = saved;
}

template <typename WideInt>
void CheckWideIntegerRejected(uint32_t arch)
{
    constexpr int kRows = 16;
    constexpr int kCols = 32;
    using WideTile = pto::Tile<pto::TileType::Vec, WideInt, kRows, kCols, pto::BLayout::RowMajor, kRows, kCols>;
    using MaskTile = pto::Tile<pto::TileType::Vec, uint8_t, kRows, kCols, pto::BLayout::RowMajor, kRows, kCols>;
    WideTile dst;
    WideTile src0;
    WideTile src1;
    MaskTile mask;
    auto& ctx = pto::perf_sim::GetCostModelCtx();
    const auto saved = ctx;
    ctx.npu_arch = arch;

    pto::TADD(dst, src0, src1);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);
    pto::TMUL(dst, src0, src1);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);
    pto::TRECIP(dst, src0);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);
    pto::TTRI<WideTile, 0>(dst, 0);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);
    pto::TCMP(mask, src0, src1, pto::CmpMode::EQ);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);
    pto::TCMPS(mask, src0, WideInt(1), pto::CmpMode::EQ);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);
    pto::TCMPS(mask, src0, src1, pto::CmpMode::EQ);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);
    if constexpr (std::is_signed_v<WideInt>) {
        pto::TABS(dst, src0);
        EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);
    }

    const char* dtypeStr = std::is_signed_v<WideInt> ? "int64" : "uint64";
    EXPECT_EQ(pto::perf_sim::EstimateLightweightCycles("TADD", kRows, kCols, dtypeStr, dtypeStr), 0U);
    ctx = saved;
}

TEST(A5DTypeExpansionFit, PublicApiWideIntegerOperandsDoNotFallbackToHalf)
{
    CheckWideIntegerRejected<int64_t>(pto::perf_sim::kAscend950Arch);
    CheckWideIntegerRejected<uint64_t>(pto::perf_sim::kAscend950Arch);
    CheckWideIntegerRejected<int64_t>(pto::perf_sim::kAscend950UrmaArch);
    CheckWideIntegerRejected<uint64_t>(pto::perf_sim::kAscend950UrmaArch);
}

TEST(A5DTypeExpansionFit, PublicApiMixedOperandWidthDowngradesToPath2D)
{
    constexpr int kRows = 16;
    constexpr int kCols = 64;
    using StaticTile = pto::Tile<pto::TileType::Vec, float, kRows, kCols, pto::BLayout::RowMajor, kRows, kCols>;
    using DynamicTile = pto::Tile<pto::TileType::Vec, float, kRows, kCols, pto::BLayout::RowMajor, -1, -1>;
    using SingleRowStatic = pto::Tile<pto::TileType::Vec, float, 1, 128, pto::BLayout::RowMajor, 1, 128>;
    using SingleRowDynamic = pto::Tile<pto::TileType::Vec, float, 1, 128, pto::BLayout::RowMajor, -1, -1>;

    auto& ctx = pto::perf_sim::GetCostModelCtx();
    const auto saved = ctx;
    ctx.npu_arch = pto::perf_sim::kAscend950Arch;

    const CostModelInput baseInput{
        .op = PtoOpcode::TADD,
        .dtype = DType::Float,
        .rows = kRows,
        .cols = kCols,
        .arch = CostModelArch::A5,
        .valid_rows = kRows,
        .valid_cols = kCols,
    };
    CostModelInput input1D = baseInput;
    input1D.a5_shape_path = A5ShapePathHint::Path1D;
    CostModelInput input2D = baseInput;
    input2D.a5_shape_path = A5ShapePathHint::Path2D;
    const uint64_t cycles1D = static_cast<uint64_t>(EstimateCycles(input1D).cycles);
    const uint64_t cycles2D = static_cast<uint64_t>(EstimateCycles(input2D).cycles);
    ASSERT_GT(cycles1D, 0U);
    ASSERT_GT(cycles2D, 0U);
    ASSERT_NE(cycles1D, cycles2D);

    StaticTile staticDst;
    StaticTile staticSrc0;
    StaticTile staticSrc1;
    DynamicTile dynamicSrc0(kRows, kCols);
    DynamicTile dynamicSrc1(kRows, kCols);
    pto::TASSIGN(staticDst, 0);
    pto::TASSIGN(staticSrc0, 4096);
    pto::TASSIGN(staticSrc1, 8192);
    pto::TASSIGN(dynamicSrc0, 12288);
    pto::TASSIGN(dynamicSrc1, 16384);

    // All static full-width operands keep Path1D.
    pto::TADD(staticDst, staticSrc0, staticSrc1);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), cycles1D);

    // Static full-width dst with any runtime-width src downgrades to Path2D.
    pto::TADD(staticDst, dynamicSrc0, staticSrc1);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), cycles2D);
    pto::TADD(staticDst, staticSrc0, dynamicSrc1);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), cycles2D);

    // Single-row tiles remain 1D even with a runtime-width source.
    SingleRowStatic rowDst;
    SingleRowDynamic rowSrc0(1, 128);
    SingleRowStatic rowSrc1;
    pto::TASSIGN(rowDst, 0);
    pto::TASSIGN(rowSrc0, 4096);
    pto::TASSIGN(rowSrc1, 8192);
    const CostModelInput rowInput1D{
        .op = PtoOpcode::TADD,
        .dtype = DType::Float,
        .rows = 1,
        .cols = 128,
        .arch = CostModelArch::A5,
        .valid_rows = 1,
        .valid_cols = 128,
        .a5_shape_path = A5ShapePathHint::Path1D,
    };
    const uint64_t expectedRow1D = static_cast<uint64_t>(EstimateCycles(rowInput1D).cycles);
    ASSERT_GT(expectedRow1D, 0U);
    pto::TADD(rowDst, rowSrc0, rowSrc1);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), expectedRow1D);

    ctx = saved;
}

template <typename Fn>
void ExpectUnsupportedAdvancesTraceWithZero(const char* expectedOp, Fn&& fn)
{
    const size_t before = pto::mocker::GetTrace().executed_pto.size();
    fn();
    const auto& executed = pto::mocker::GetTrace().executed_pto;
    ASSERT_EQ(executed.size(), before + 1);
    EXPECT_EQ(executed.back().name, expectedOp);
    EXPECT_EQ(executed.back().total_cycles, 0U);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);
}

TEST(A5DTypeExpansionFit, A2A3UnsupportedA5OnlyOpsRecordZeroAndAdvanceTrace)
{
    constexpr uint32_t kA2A3Arch = 2201;
    auto& ctx = pto::perf_sim::GetCostModelCtx();
    const auto saved = ctx;
    ctx.npu_arch = kA2A3Arch;

    using HalfTile = pto::Tile<pto::TileType::Vec, half, 16, 64, pto::BLayout::RowMajor, 16, 64>;
    using U16Tile = pto::Tile<pto::TileType::Vec, uint16_t, 16, 64, pto::BLayout::RowMajor, 16, 64>;
    using I64Tile = pto::Tile<pto::TileType::Vec, int64_t, 16, 8, pto::BLayout::RowMajor, -1, -1>;
    using U32IdxTile = pto::Tile<pto::TileType::Vec, uint32_t, 16, 8, pto::BLayout::RowMajor, -1, -1>;
    using ByteSmall = pto::Tile<pto::TileType::Vec, int8_t, 8, 64, pto::BLayout::RowMajor, -1, -1>;
    using ByteLarge = pto::Tile<pto::TileType::Vec, int8_t, 9, 96, pto::BLayout::RowMajor, -1, -1>;

    HalfTile hDst, hSrc0, hSrc1;
    U16Tile uDst, uSrc0, uSrc1;
    I64Tile wDst(16, 8), wSrc(16, 8);
    U32IdxTile wIdx(16, 8);
    ByteSmall small(8, 64);
    ByteLarge large(9, 96);

    pto::TADD(hDst, hSrc0, hSrc1);
    ASSERT_GT(pto::mocker::GetLastPtoInstrCycles(), 0U);
    ExpectUnsupportedAdvancesTraceWithZero("TSUB", [&] { pto::TSUB(uDst, uSrc0, uSrc1); });

    pto::TADD(hDst, hSrc0, hSrc1);
    ASSERT_GT(pto::mocker::GetLastPtoInstrCycles(), 0U);
    ExpectUnsupportedAdvancesTraceWithZero("TSCATTER", [&] { pto::TSCATTER(wDst, wSrc, wIdx); });

    pto::TADD(hDst, hSrc0, hSrc1);
    ASSERT_GT(pto::mocker::GetLastPtoInstrCycles(), 0U);
    ExpectUnsupportedAdvancesTraceWithZero("TEXTRACT", [&] { pto::TEXTRACT(small, large, 1, 32); });

    pto::TADD(hDst, hSrc0, hSrc1);
    ASSERT_GT(pto::mocker::GetLastPtoInstrCycles(), 0U);
    ExpectUnsupportedAdvancesTraceWithZero("TINSERT", [&] { pto::TINSERT(large, small, 1, 32); });

    ctx = saved;
}

TEST(A5DTypeExpansionFit, A2A3RejectsNonLegacyFp8MatmulWithoutFabricatedCycles)
{
    constexpr uint32_t kA2A3Arch = 2201;
    auto& ctx = pto::perf_sim::GetCostModelCtx();
    const auto saved = ctx;
    ctx.npu_arch = kA2A3Arch;

    using HalfTile = pto::Tile<pto::TileType::Vec, half, 16, 64, pto::BLayout::RowMajor, 16, 64>;
    using LeftFp8 =
        pto::Tile<pto::TileType::Left, float8_e4m3_t, 32, 128, pto::BLayout::ColMajor, -1, -1, pto::SLayout::RowMajor>;
    using RightFp8 =
        pto::Tile<pto::TileType::Right, float8_e5m2_t, 128, 32, pto::BLayout::RowMajor, -1, -1, pto::SLayout::ColMajor>;
    using AccF32 = pto::Tile<pto::TileType::Acc, float, 32, 32, pto::BLayout::ColMajor, -1, -1, pto::SLayout::RowMajor>;

    HalfTile hDst, hSrc0, hSrc1;
    LeftFp8 matA(32, 128);
    RightFp8 matB(128, 32);
    AccF32 matC(32, 32);

    pto::TADD(hDst, hSrc0, hSrc1);
    ASSERT_GT(pto::mocker::GetLastPtoInstrCycles(), 0U);
    ExpectUnsupportedAdvancesTraceWithZero("TMATMUL", [&] { pto::TMATMUL(matC, matA, matB); });

    pto::TADD(hDst, hSrc0, hSrc1);
    ASSERT_GT(pto::mocker::GetLastPtoInstrCycles(), 0U);
    ExpectUnsupportedAdvancesTraceWithZero("TMATMUL", [&] { pto::TMATMUL<pto::AccPhase::Final>(matC, matA, matB); });

    ctx = saved;
}

void CheckA5SkippedPathValidation(uint32_t arch)
{
    auto& ctx = pto::perf_sim::GetCostModelCtx();
    const auto saved = ctx;
    ctx.npu_arch = arch;

    using U16 = pto::Tile<pto::TileType::Vec, uint16_t, 16, 64, pto::BLayout::RowMajor, 16, 64>;
    using U16Dyn = pto::Tile<pto::TileType::Vec, uint16_t, 16, 64, pto::BLayout::RowMajor, -1, -1>;
    using U16ColMajor = pto::Tile<pto::TileType::Vec, uint16_t, 16, 64, pto::BLayout::ColMajor, 16, 64>;
    using U16Mat = pto::Tile<pto::TileType::Mat, uint16_t, 16, 64, pto::BLayout::RowMajor, 16, 64>;
    using F16 = pto::Tile<pto::TileType::Vec, half, 16, 64, pto::BLayout::RowMajor, 16, 64>;
    using I8Src = pto::Tile<pto::TileType::Vec, int8_t, 16, 64, pto::BLayout::RowMajor, 16, 64>;
    using BadIdxFloat = pto::Tile<pto::TileType::Vec, float, 1, 64, pto::BLayout::RowMajor, 1, 64>;
    using BadIdxRows = pto::Tile<pto::TileType::Vec, int32_t, 2, 64, pto::BLayout::RowMajor, 2, 64>;
    using SortSrcF32 = pto::Tile<pto::TileType::Vec, float, 16, 32, pto::BLayout::RowMajor, -1, -1>;
    using SortIdxU32 = pto::Tile<pto::TileType::Vec, uint32_t, 16, 32, pto::BLayout::RowMajor, -1, -1>;
    using SortDstF32 = pto::Tile<pto::TileType::Vec, float, 16, 64, pto::BLayout::RowMajor, -1, -1>;

    U16 dst, src0, src1;
    U16Dyn mismatchShape(8, 32);
    U16ColMajor colDst, colSrc0, colSrc1;
    U16Mat matDst;
    F16 halfSrc;
    I8Src i8Src, i8Tmp;
    BadIdxFloat badIdxFloat;
    BadIdxRows badIdxRows;
    SortSrcF32 sortSrc(16, 32);
    SortIdxU32 sortIdx(16, 32);
    SortIdxU32 sortIdxMismatch(8, 32);
    SortDstF32 sortDstOk(16, 64);
    SortDstF32 sortDstTooNarrow(16, 32);

    pto::TADD(dst, src0, src1);
    ASSERT_GT(pto::mocker::GetLastPtoInstrCycles(), 0U);
    ExpectUnsupportedAdvancesTraceWithZero("TADD", [&] { pto::TADD(dst, src0, halfSrc); });
    ExpectUnsupportedAdvancesTraceWithZero("TADD", [&] { pto::TADD(dst, src0, mismatchShape); });
    ExpectUnsupportedAdvancesTraceWithZero("TADD", [&] { pto::TADD(colDst, colSrc0, colSrc1); });
    ExpectUnsupportedAdvancesTraceWithZero("TADD", [&] { pto::TADD(matDst, src0, src1); });
    ExpectUnsupportedAdvancesTraceWithZero("TCOLARGMAX", [&] { pto::TCOLARGMAX(badIdxFloat, i8Src, i8Tmp); });
    ExpectUnsupportedAdvancesTraceWithZero("TCOLARGMAX", [&] { pto::TCOLARGMAX(badIdxRows, i8Src, i8Tmp); });
    ExpectUnsupportedAdvancesTraceWithZero("TSORT32", [&] { pto::TSORT32(sortDstOk, sortSrc, sortIdxMismatch); });
    ExpectUnsupportedAdvancesTraceWithZero("TSORT32", [&] { pto::TSORT32(sortDstTooNarrow, sortSrc, sortIdx); });

    ctx = saved;
}

TEST(A5DTypeExpansionFit, A5SkippedVectorPathsValidateOperandConsistency)
{
    CheckA5SkippedPathValidation(pto::perf_sim::kAscend950Arch);
    CheckA5SkippedPathValidation(pto::perf_sim::kAscend950UrmaArch);
}

} // namespace
