#!/usr/bin/python3
# coding=utf-8
# --------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

import os
import numpy as np


def gen_golden_data(case_name, param):
    dtype = param.dtype

    dst_tile_row, dst_tile_col = param.dst_tile_row, param.dst_tile_col
    src0_tile_row, src0_tile_col = param.src0_tile_row, param.src0_tile_col
    src1_tile_row, src1_tile_col = param.src1_tile_row, param.src1_tile_col
    h_valid, w_valid = param.valid_row, param.valid_col

    # Sample the complete float32 subnormal bit interval, including both endpoints.
    if param.custom_name == "TDIVTest.case_float_hp_subnormal_range":
        subnormal_bits = np.array(
            [1 + (0x007FFFFF * i) // (src0_tile_row * src0_tile_col - 1)
             for i in range(src0_tile_row * src0_tile_col)],
            dtype=np.uint32,
        )
        input1 = subnormal_bits.view(np.float32).reshape(src0_tile_row, src0_tile_col)
        input2 = np.ones((src1_tile_row, src1_tile_col), dtype=np.float32)
    # Generate random input arrays
    elif dtype in (np.int64, np.uint64):
        input1 = np.random.randint(1, 1000, size=[src0_tile_row, src0_tile_col]).astype(dtype)
        input2 = np.random.randint(1, 20, size=[src1_tile_row, src1_tile_col]).astype(dtype)
        if dtype == np.int64:
            input1.flat[:5] = [np.iinfo(np.int64).min, -7, 7, np.iinfo(np.int64).max, np.iinfo(np.int64).min]
            input2.flat[:5] = [np.iinfo(np.int64).min, 3, -3, 0, -1]
        else:
            input1.flat[:3] = [np.iinfo(np.uint64).max, 7, 0]
            input2.flat[:3] = [3, 0, np.iinfo(np.uint64).max]
    elif dtype in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32):
        dtype_info = np.iinfo(dtype)
        input1 = np.random.randint(dtype_info.min, dtype_info.max,
            size=[src0_tile_row, src0_tile_col]).astype(dtype)
        input2 = np.random.randint(dtype_info.min, dtype_info.max,
            size=[src1_tile_row, src1_tile_col]).astype(dtype)
    else:
        dtype_info = np.finfo(dtype)
        input1 = np.random.uniform(low=dtype_info.min, high=dtype_info.max,
            size=[src0_tile_row, src0_tile_col]).astype(dtype)
        input2 = np.random.uniform(low=dtype_info.min, high=dtype_info.max,
            size=[src1_tile_row, src1_tile_col]).astype(dtype)

    if case_name == "TDIVTest.case_half_hp_subnormal":
        # Cover both sides of the normal boundary and rounding at the smallest subnormal.
        bits = np.array([1, 2, 3, 5, 1023, 1024, 1025, 2047], dtype=np.uint16)
        input1[:] = np.tile(bits.view(np.float16), 8).reshape(2, 32)
        divisors = np.array([1, 1.5, 2, 3, 4, 1024, 2048, -1.5], dtype=np.float16)
        input2[:] = np.repeat(divisors, 8).reshape(2, 32)

    # Perform the operation
    golden = np.zeros([dst_tile_row, dst_tile_col]).astype(dtype)
    if dtype in (np.int64, np.uint64):
        for i in range(h_valid):
            for j in range(w_valid):
                lhs = int(input1[i, j])
                rhs = int(input2[i, j])
                if rhs == 0:
                    value = 0
                elif dtype == np.int64 and lhs == np.iinfo(np.int64).min and rhs == -1:
                    value = lhs
                else:
                    quotient = abs(lhs) // abs(rhs)
                    value = -quotient if (lhs < 0) != (rhs < 0) else quotient
                golden[i, j] = value
    elif case_name == "TDIVTest.case_half_hp_subnormal":
        golden[:] = input1.astype(np.float64) / input2.astype(np.float64)
    else:
        golden[0:h_valid, 0:w_valid] = input1[0:h_valid, 0:w_valid] / input2[0:h_valid, 0:w_valid]

    if "inplace" in case_name and w_valid < dst_tile_col:
        golden[0:h_valid, w_valid:dst_tile_col] = input1[0:h_valid, w_valid:dst_tile_col]

    # Save the input and golden data to binary files
    input1.tofile("input1.bin")
    input2.tofile("input2.bin")
    golden.tofile("golden.bin")


class TDivParams:
    def __init__(self, dtype, dst_tile_row, dst_tile_col, src0_tile_row, src0_tile_col,
        src1_tile_row, src1_tile_col, valid_row, valid_col, high_precision=False, custom_name=None):
        self.dtype = dtype
        self.dst_tile_row = dst_tile_row
        self.dst_tile_col = dst_tile_col
        self.src0_tile_row = src0_tile_row
        self.src0_tile_col = src0_tile_col
        self.src1_tile_row = src1_tile_row
        self.src1_tile_col = src1_tile_col
        self.valid_row = valid_row
        self.valid_col = valid_col
        self.high_precision = high_precision
        self.custom_name = custom_name


def generate_case_name(param):
    dtype_str = {
        np.float32: 'float',
        np.float16: 'half',
        np.int8: 'int8',
        np.int32: 'int32',
        np.int64: 'int64',
        np.uint64: 'uint64',
        np.int16: 'int16'
    }[param.dtype]
    if param.high_precision:
        dtype_str += '_hp'
    return f"TDIVTest.case_{dtype_str}_{param.dst_tile_row}x{param.dst_tile_col}_\
{param.src0_tile_row}x{param.src0_tile_col}_{param.src1_tile_row}x{param.src1_tile_col}_\
{param.valid_row}x{param.valid_col}"

if __name__ == "__main__":
    # Get the absolute path of the script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    testcases_dir = os.path.join(script_dir, "testcases")

    # Ensure the testcases directory exists
    if not os.path.exists(testcases_dir):
        os.makedirs(testcases_dir)

    case_params_list = [
        TDivParams(np.float32, 64, 64, 64, 64, 64, 64, 64, 64),
        TDivParams(np.int32, 64, 64, 64, 64, 64, 64, 64, 64),
        TDivParams(np.int16, 64, 64, 64, 64, 64, 64, 64, 64),
        TDivParams(np.float16, 16, 256, 16, 256, 16, 256, 16, 256),
        TDivParams(np.float16, 16, 64, 16, 128, 16, 128, 16, 64),
        TDivParams(np.float32, 16, 32, 16, 64, 16, 32, 16, 32),
        TDivParams(np.int16, 32, 128, 32, 128, 32, 256, 32, 128),
        TDivParams(np.int32, 16, 32, 16, 64, 16, 32, 16, 32),
        TDivParams(np.float16, 16, 64, 16, 128, 16, 128, 16, 63),
        TDivParams(np.float32, 16, 32, 16, 64, 16, 32, 16, 31),
        TDivParams(np.int16, 32, 128, 32, 128, 32, 256, 32, 127),
        TDivParams(np.int32, 16, 32, 16, 64, 16, 32, 16, 31),
        TDivParams(np.float32, 2, 16, 2, 16, 2, 16, 2, 16, True),
        TDivParams(np.float32, 1, 64, 1, 64, 1, 64, 1, 64, True,
                   custom_name="TDIVTest.case_float_hp_subnormal_range"),
        TDivParams(np.float16, 2, 32, 2, 32, 2, 32, 2, 32, True),
        TDivParams(np.int64, 4, 16, 4, 16, 4, 16, 4, 16),
        TDivParams(np.uint64, 4, 16, 4, 16, 4, 16, 4, 16),
        TDivParams(np.int64, 4, 64, 4, 64, 4, 64, 4, 64),
        TDivParams(np.uint64, 4, 64, 4, 64, 4, 64, 4, 64),
        TDivParams(np.int64, 4, 32, 4, 32, 4, 32, 4, 32, custom_name="TDIVTest.case_int64_4x32_inplace"),
TDivParams(np.uint64, 4, 32, 4, 32, 4, 32, 4, 32, custom_name="TDIVTest.case_uint64_4x32_inplace"),
        TDivParams(np.int64, 1, 1024, 1, 1024, 1, 1024, 1, 1024, custom_name="TDIVTest.case_int64_1x1024_inplace"),
        TDivParams(np.int64, 1, 2048, 1, 2048, 1, 2048, 1, 2045, custom_name="TDIVTest.case_int64_1x2048_2045_inplace"),
        TDivParams(np.int64, 4, 64, 4, 64, 4, 64, 4, 40, custom_name="TDIVTest.case_int64_4x64_40_inplace"),
        TDivParams(np.float16, 2, 32, 2, 32, 2, 32, 2, 32, True, custom_name="TDIVTest.case_half_hp_subnormal"),
    ]

    for param in case_params_list:
        case_name = param.custom_name if param.custom_name else generate_case_name(param)
        if not os.path.exists(case_name):
            os.makedirs(case_name)
        original_dir = os.getcwd()
        os.chdir(case_name)
        gen_golden_data(case_name, param)
        os.chdir(original_dir)
