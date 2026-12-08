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

np.random.seed(2025)


def trunc_divide(lhs, rhs):
    shape = np.broadcast(lhs, rhs).shape
    quotient = np.zeros(shape, dtype=np.result_type(lhs, rhs))
    remainder = np.zeros(shape, dtype=quotient.dtype)
    np.floor_divide(lhs, rhs, out=quotient, where=rhs != 0)
    np.remainder(lhs, rhs, out=remainder, where=rhs != 0)
    negative = (np.signbit(lhs) ^ np.signbit(rhs)) & (rhs != 0)
    return np.where(negative & (remainder != 0), quotient + 1, quotient).astype(lhs.dtype)


def gen_golden_data(params):
    dtype = param.dtype
    [dst_row, dst_col] = [param.dst_row, param.dst_col]
    [src0_row, src0_col] = [param.src0_row, param.src0_col]
    [src1_row, src1_col] = [param.src1_row, param.src1_col]

    is_int = np.issubdtype(dtype, np.integer)

    def rand_src0(shape):
        if is_int:
            if np.dtype(dtype).itemsize == 8:
                return np.random.randint(1, 1 << 28, size=shape, dtype=np.int64).astype(dtype)
            return np.random.randint(1, 10, size=shape).astype(dtype)
        return np.random.uniform(low=-10, high=10, size=shape).astype(dtype)

    def rand_src1(shape):
        if is_int:
            if np.dtype(dtype).itemsize == 8:
                return np.random.randint(1, 1 << 28, size=shape, dtype=np.int64).astype(dtype)
            return np.random.randint(1, 10, size=shape).astype(dtype)
        return np.random.uniform(low=1, high=10, size=shape).astype(dtype)

    if param.src0eqdst:
        src0 = rand_src0((src0_row, src0_col))
        src0.tofile("input0.bin")
        src1 = rand_src1((src1_row, src1_col))
        src1.tofile("input1.bin")

        reps = (dst_col + src1_col - 1) // src1_col
        src1_expand = np.tile(src1, (1, reps))[:, :dst_col]

        golden = trunc_divide(src0, src1_expand) if is_int else src0 / src1_expand
    else:
        src0 = rand_src0((src1_row, src1_col))
        src0.tofile("input0.bin")
        src1 = rand_src1((src0_row, src0_col))
        src1.tofile("input1.bin")

        reps = (dst_col + src0_col - 1) // src0_col
        src1_expand = np.tile(src1, (1, reps))[:, :dst_col]

        golden = trunc_divide(src1_expand, src0) if is_int else src1_expand / src0

    golden.tofile("golden.bin")

    output = np.zeros((dst_row, dst_col)).astype(dtype)
    return output, src0, src1, golden


class TrowexpandParams:
    def __init__(self, dtype, dst_row, dst_col, src0_row, src0_col, src1_row, src1_col, src0eqdst, is_rowmajor):
        self.dtype = dtype
        self.dst_row = dst_row
        self.dst_col = dst_col
        self.src0_row = src0_row
        self.src0_col = src0_col
        self.src1_row = src1_row
        self.src1_col = src1_col
        self.src0eqdst = src0eqdst
        self.is_rowmajor = is_rowmajor
        self.min_divisor = False


def generate_case_name(param):
    dtype_str = {
        np.float32: "fp32",
        np.float16: "fp16",
        np.int32: "int32",
        np.int16: "int16",
        np.uint32: "uint32",
        np.uint16: "uint16",
        np.int64: "int64",
        np.uint64: "uint64",
    }[param.dtype]
    if param.min_divisor:
        return f"TRowExpandDivTest.case_{dtype_str}_{param.dst_row}_{param.dst_col}_min_divisor"
    return f"TRowExpandDivTest.case_{dtype_str}_{param.dst_row}_{param.dst_col}"


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    testcases_dir = os.path.join(script_dir, "testcases")

    if not os.path.exists(testcases_dir):
        os.makedirs(testcases_dir)

    case_params_list = [
        TrowexpandParams(np.float32, 40, 64, 40, 64, 40, 1, True, False),
        TrowexpandParams(np.float32, 16, 256, 16, 256, 16, 1, True, False),
        TrowexpandParams(np.float16, 16, 32, 16, 32, 16, 1, True, False),
        TrowexpandParams(np.float16, 32, 512, 32, 512, 32, 1, True, False),
        TrowexpandParams(np.float32, 24, 64, 24, 64, 24, 8, True, True),
        TrowexpandParams(np.float16, 32, 32, 32, 32, 32, 16, True, True),
        TrowexpandParams(np.float32, 16, 128, 16, 1, 16, 128, False, False),
        TrowexpandParams(np.float16, 32, 64, 32, 1, 32, 64, False, False),
        TrowexpandParams(np.float32, 20, 64, 20, 8, 20, 64, False, True),
        TrowexpandParams(np.float16, 16, 64, 16, 16, 16, 64, False, True),
        TrowexpandParams(np.float32, 40, 32, 40, 32, 40, 1, True, False),
        TrowexpandParams(np.float16, 16, 128, 16, 128, 16, 1, True, False),
        TrowexpandParams(np.float32, 8, 32, 8, 32, 8, 8, True, True),
        TrowexpandParams(np.float16, 8, 128, 8, 128, 8, 16, True, True),
        TrowexpandParams(np.int32, 16, 32, 16, 32, 16, 1, True, False),
        TrowexpandParams(np.int16, 16, 64, 16, 64, 16, 1, True, False),
        TrowexpandParams(np.uint32, 16, 32, 16, 32, 16, 1, True, False),
        TrowexpandParams(np.uint16, 16, 64, 16, 64, 16, 1, True, False),
        TrowexpandParams(np.int64, 16, 32, 16, 32, 16, 1, True, False),
        TrowexpandParams(np.int64, 24, 64, 24, 64, 24, 4, True, True),
        TrowexpandParams(np.uint64, 16, 32, 16, 32, 16, 1, True, False),
        TrowexpandParams(np.int64, 16, 32, 16, 32, 16, 1, True, False),
    ]

    large_divisor_case = case_params_list[-1]
    large_divisor_case.min_divisor = True
    int64_min = np.iinfo(np.int64).min
    int64_max = np.iinfo(np.int64).max
    src0_values = [int64_min, int64_max, -1, 0, 123456789]
    src1_values = [int64_min, int64_min, int64_min, int64_min, int64_min]

    for _, param in enumerate(case_params_list):
        case_name = generate_case_name(param)
        if not os.path.exists(case_name):
            os.makedirs(case_name)
        original_dir = os.getcwd()
        os.chdir(case_name)
        gen_golden_data(param)
        if param is large_divisor_case:
            src0 = np.tile(np.asarray(src0_values, dtype=np.int64), (param.src0_row, param.src0_col))[
                : param.src0_row, : param.src0_col
            ]
            src1 = np.tile(np.asarray(src1_values, dtype=np.int64), (param.src1_row, param.src1_col))[
                : param.src1_row, : param.src1_col
            ]
            src0.tofile("input0.bin")
            src1.tofile("input1.bin")
            reps = (param.dst_col + param.src1_col - 1) // param.src1_col
            src1_expand = np.tile(src1, (1, reps))[:, : param.dst_col]
            golden = trunc_divide(src0, src1_expand)
            golden.tofile("golden.bin")
        os.chdir(original_dir)
