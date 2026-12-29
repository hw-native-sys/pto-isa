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

np.random.seed(19)


def gen_golden_data_trem(case_name, param):
    dtype = param.dtype

    tile_row, tile_col = param.tile_row, param.tile_col
    h_valid, w_valid = [param.valid_row, param.valid_col]

    if np.issubdtype(dtype, np.integer):
        value_max = np.iinfo(dtype).max
        value_min = np.iinfo(dtype).min
    else:
        value_max = np.finfo(dtype).max / 100
        value_min = np.finfo(dtype).min / 100

    if dtype == np.int64:
        input1 = np.random.randint(-1000000, 1000000, size=(h_valid, w_valid)).astype(dtype)
        input2 = np.random.randint(-1000, 1000, size=(h_valid, w_valid)).astype(dtype)
        if param.use_edge_cases:
            int_min, int_max = int(np.iinfo(dtype).min), int(np.iinfo(dtype).max)
            pairs = np.array(
                [
                    (-7, 3),
                    (7, -3),
                    (-7, -3),
                    (7, 3),
                    (-6, 3),
                    (6, -3),
                    (-6, -3),
                    (6, 3),
                    (0, -3),
                    (-1, 3),
                    (1, -3),
                    (int_min, -1),
                    (int_min, 3),
                    (int_max, -3),
                    (int_min, int_max),
                    (int_max, int_min),
                    (-1, int_min),
                    (1, int_min),
                    (int_min, int_min),
                    (int_max, 0),
                    (int_min, 0),
                    (0, 0),
                    (-7, 0),
                    (-(2**53 + 1), 2**32 + 1),
                    (2**53 + 1, -(2**32 + 1)),
                ],
                dtype=dtype,
            )
            input1 = np.resize(pairs[:, 0], (h_valid, w_valid))
            input2 = np.resize(pairs[:, 1], (h_valid, w_valid))
        else:
            input1.flat[:4] = [np.iinfo(np.int64).min, -7, 7, np.iinfo(np.int64).max]
            input2.flat[:4] = [-1, 3, -3, 0]
        golden = np.zeros_like(input1)
        for i in range(h_valid):
            for j in range(w_valid):
                lhs = int(input1[i, j])
                rhs = int(input2[i, j])
                golden[i, j] = -1 if rhs == 0 else lhs % rhs
    elif dtype == np.uint64:
        input1 = np.random.randint(0, 2000000, size=(h_valid, w_valid)).astype(dtype)
        input2 = np.random.randint(1, 1000, size=(h_valid, w_valid)).astype(dtype)
        uint_max = int(np.iinfo(dtype).max)
        pairs = np.array(
            [
                (uint_max, 3),
                (7, 0),
                (0, uint_max),
                (0, 0),
                (uint_max, 0),
                (uint_max, 1),
                (uint_max, uint_max),
                (uint_max, 2**63),
                (uint_max - 1, uint_max),
                (2**63, 3),
                (2**63, 2**63 + 1),
                (2**63 + 1, 2**63),
                (2**53 + 1, 2**32 + 1),
                (uint_max, 2**32 + 1),
            ],
            dtype=dtype,
        )
        if param.use_edge_cases:
            input1 = np.resize(pairs[:, 0], (h_valid, w_valid))
            input2 = np.resize(pairs[:, 1], (h_valid, w_valid))
        else:
            input1.flat[: len(pairs)] = pairs[:, 0]
            input2.flat[: len(pairs)] = pairs[:, 1]
        golden = np.full_like(input1, uint_max)
        nonzero = input2 != 0
        golden[nonzero] = input1[nonzero] % input2[nonzero]
    else:
        if dtype == np.float32 and param.use_edge_cases:
            # finite-result edge pairs: +-0, subnormals, huge/tiny ratios,
            # sign-flip remainders (x % +-inf is a known upstream gap, left out)
            vals1 = [
                0.0, -0.0, 1e-40, -1e-40, np.finfo(np.float32).max, 7.0, -7.0, 511.5, 1e-30, -256.75,
                1.1754944e-38, 8388608.5, 5.25, -13.5,
            ]
            vals2 = [
                3.0, -3.0, 1e-40, 2e-40, 1e-30, -3.0, 3.0, 512.0, 1e-40, 255.5, 7.0, 4096.0, 2.5, -0.125,
            ]
            input1 = np.resize(np.array(vals1, dtype=np.float32), (h_valid, w_valid))
            input2 = np.resize(np.array(vals2, dtype=np.float32), (h_valid, w_valid))
        else:
            input1 = np.random.uniform(low=value_min, high=value_max, size=(h_valid, w_valid)).astype(dtype)
            input2 = np.random.uniform(low=value_min, high=value_max, size=(h_valid, w_valid)).astype(dtype)
        if dtype == np.float32 and (case_name == "TREMTest.case10" or param.use_edge_cases):
            # Include subnormal and normal*normal pairs where rem * div underflows to -0.0f.
            tiny = np.nextafter(np.float32(0), np.float32(1))
            input1.flat[-10:] = [-tiny, tiny, -tiny, tiny, -1e-26, 1e-26, -0.5, 0.5, -0.0, 0.0]
            input2.flat[-10:] = [0.25, -0.25, -0.25, 0.25, 1e-20, -1e-20, 0.25, -0.25, 0.25, -0.25]
        golden = input1 % input2

    if "inplace" in case_name and (w_valid < tile_col or h_valid < tile_row):
        full_input1 = np.zeros([tile_row, tile_col]).astype(dtype)
        full_input2 = np.zeros([tile_row, tile_col]).astype(dtype)
        full_golden = np.zeros([tile_row, tile_col]).astype(dtype)
        full_input1[0:h_valid, 0:w_valid] = input1
        full_input2[0:h_valid, 0:w_valid] = input2
        full_golden[0:h_valid, 0:w_valid] = golden
        input1 = full_input1
        input2 = full_input2
        golden = full_golden

    # Apply valid region constraints
    output = np.zeros(h_valid * w_valid).astype(dtype)

    # Save the input and golden data to binary files
    input1.tofile("input1.bin")
    input2.tofile("input2.bin")
    golden.tofile("golden.bin")

    return output, input1, input2, golden


class TremParams:
    def __init__(self, name, dtype, tile_row, tile_col, valid_row, valid_col, use_edge_cases=False):
        self.name = name
        self.dtype = dtype
        self.tile_row = tile_row
        self.tile_col = tile_col
        self.valid_row = valid_row
        self.valid_col = valid_col
        self.use_edge_cases = use_edge_cases


if __name__ == "__main__":
    # Get the absolute path of the script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    testcases_dir = os.path.join(script_dir, "testcases")

    # Ensure the testcases directory exists
    if not os.path.exists(testcases_dir):
        os.makedirs(testcases_dir)

    case_params_list = [
        TremParams("TREMTest.case1", np.uint16, 64, 64, 64, 64),
        TremParams("TREMTest.case2", np.uint16, 64, 64, 63, 63),
        TremParams("TREMTest.case3", np.uint16, 1, 16384, 1, 16384),
        TremParams("TREMTest.case4", np.uint16, 2048, 16, 2048, 16),
        TremParams("TREMTest.case5", np.float32, 32, 32, 32, 32),
        TremParams("TREMTest.case6", np.uint32, 8, 8, 8, 8),
        TremParams("TREMTest.case7", np.float16, 32, 32, 31, 31),
        TremParams("TREMTest.case8", np.int16, 16, 16, 16, 16),
        TremParams("TREMTest.case9", np.int32, 8, 8, 8, 8),
        TremParams("TREMTest.case10", np.float32, 64, 64, 64, 64),
        TremParams("TREMTest.case11", np.float32, 128, 128, 96, 96),
        TremParams("TREMTest.case12", np.float32, 128, 128, 96, 97),
        TremParams("TREMTest.case_int64_4x16", np.int64, 4, 16, 4, 16),
        TremParams("TREMTest.case_uint64_4x16", np.uint64, 4, 16, 4, 16),
        TremParams("TREMTest.case_int64_4x64", np.int64, 4, 64, 4, 64),
        TremParams("TREMTest.case_uint64_4x64", np.uint64, 4, 64, 4, 64),
        TremParams("TREMTest.case_int64_32x32", np.int64, 32, 32, 32, 32),
        TremParams("TREMTest.case_uint64_32x32", np.uint64, 32, 32, 32, 32),
        TremParams("TREMTest.case_int64_4x32_inplace", np.int64, 4, 32, 4, 32),
        TremParams("TREMTest.case_uint64_4x32_inplace", np.uint64, 4, 32, 4, 32),
        TremParams("TREMTest.case_int64_1x1024_inplace", np.int64, 1, 1024, 1, 1024),
        TremParams("TREMTest.case_int64_1x2048_2045_inplace", np.int64, 1, 2048, 1, 2045),
        TremParams("TREMTest.case_int64_4x64_40_inplace", np.int64, 4, 64, 4, 40),
        TremParams("TREMTest.case_uint64_edge_4x64", np.uint64, 4, 64, 4, 64, use_edge_cases=True),
        TremParams("TREMTest.case_uint64_edge_4x64_40_inplace", np.uint64, 4, 64, 4, 40, use_edge_cases=True),
        TremParams("TREMTest.case_int64_floor_4x64", np.int64, 4, 64, 4, 64, use_edge_cases=True),
        TremParams("TREMTest.case_int64_floor_4x64_40_inplace", np.int64, 4, 64, 4, 40, use_edge_cases=True),
        TremParams("TREMTest.case_hp_vec1", np.float32, 1, 64, 1, 64),
        TremParams("TREMTest.case_hp_vec2", np.float32, 2, 64, 2, 64),
        TremParams("TREMTest.case_hp_vec4", np.float32, 4, 64, 4, 64),
        TremParams("TREMTest.case_hp_vec8", np.float32, 8, 64, 8, 64),
        TremParams("TREMTest.case_hp_row1", np.float32, 1, 512, 1, 512),
        TremParams("TREMTest.case_hp_tail", np.float32, 4, 128, 4, 65),
        TremParams("TREMTest.case_hp_edge_8x64", np.float32, 8, 64, 8, 64, use_edge_cases=True),
        TremParams("TREMTest.case_hp_edge_1x64", np.float32, 1, 64, 1, 64, use_edge_cases=True),
        TremParams("TREMTest.case_hp_inplace", np.float32, 8, 64, 8, 64),
        TremParams("TREMTest.case_hp_v16", np.float32, 16, 64, 16, 64),
        TremParams("TREMTest.case_hp_v24", np.float32, 24, 64, 24, 64),
        TremParams("TREMTest.case_hp_v32", np.float32, 32, 64, 32, 64),
        TremParams("TREMTest.case_hp_v48", np.float32, 48, 64, 48, 64),
    ]

    for param in case_params_list:
        case_name = param.name
        if not os.path.exists(case_name):
            os.makedirs(case_name)
        original_dir = os.getcwd()
        os.chdir(case_name)
        gen_golden_data_trem(case_name, param)
        os.chdir(original_dir)
