#!/usr/bin/python3
# coding=utf-8
# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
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


def gen_golden_data(case_name, param):
    dtype = param.dtype

    dst_tile_row, dst_tile_col = param.dst_tile_row, param.dst_tile_col
    src0_tile_row, src0_tile_col = param.src0_tile_row, param.src0_tile_col
    src1_tile_row, src1_tile_col = param.src1_tile_row, param.src1_tile_col
    v_valid_row, v_valid_col0, v_valid_col1 = param.valid_row, param.valid_col0, param.valid_col1

    # Generate input arrays
    input1_valid = np.random.uniform(-1000, 1000, size=(v_valid_row, v_valid_col0)).astype(dtype)
    input2_valid = np.random.uniform(-1000, 1000, size=(v_valid_row, v_valid_col1)).astype(dtype)
    input1 = np.zeros([src0_tile_row, src0_tile_col]).astype(dtype)
    input2 = np.zeros([src1_tile_row, src1_tile_col]).astype(dtype)
    input1[0:v_valid_row, 0:v_valid_col0] = input1_valid
    input2[0:v_valid_row, 0:v_valid_col1] = input2_valid

    # Perform the concat operation
    golden = np.zeros([dst_tile_row, dst_tile_col]).astype(dtype)
    golden[0:v_valid_row, 0:v_valid_col0] = input1[0:v_valid_row, 0:v_valid_col0]
    golden[0:v_valid_row, v_valid_col0:v_valid_col0 + v_valid_col1] = input2[0:v_valid_row, 0:v_valid_col1]

    # Save the input and golden data to binary files
    input1.tofile("input1.bin")
    input2.tofile("input2.bin")
    golden.tofile("golden.bin")


class TConcatParams:
    def __init__(self, dtype, dst_h, dst_w, src0_h, src0_w, src1_h, src1_w, valid_row, valid_col0, valid_col1):
        self.dtype = dtype
        self.dst_tile_row = dst_h
        self.dst_tile_col = dst_w
        self.src0_tile_row = src0_h
        self.src0_tile_col = src0_w
        self.src1_tile_row = src1_h
        self.src1_tile_col = src1_w
        self.valid_row = valid_row
        self.valid_col0 = valid_col0
        self.valid_col1 = valid_col1


def generate_case_name(param):
    dtype_str = {
        np.float32: 'float',
        np.float16: 'half',
        np.int8: 'int8',
        np.int32: 'int32',
        np.int16: 'int16'
    }[param.dtype]
    return f"TCONCATTest.case_{dtype_str}_{param.dst_tile_row}x{param.dst_tile_col}_\
{param.src0_tile_row}x{param.src0_tile_col}_{param.src1_tile_row}x{param.src1_tile_col}_\
{param.valid_row}x{param.valid_col0}_{param.valid_row}x{param.valid_col1}"


if __name__ == "__main__":
    # Get the absolute path of the script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    testcases_dir = os.path.join(script_dir, "testcases")

    # Ensure the testcases directory exists
    if not os.path.exists(testcases_dir):
        os.makedirs(testcases_dir)

    case_params_list = [
        TConcatParams(np.float32, 64, 128, 64, 64, 64, 64, 64, 64, 64),
        TConcatParams(np.int32, 64, 128, 64, 64, 64, 64, 64, 64, 64),
        TConcatParams(np.float16, 16, 256, 16, 128, 16, 128, 16, 128, 128),
        TConcatParams(np.float32, 16, 64, 16, 32, 16, 32, 16, 32, 32),
        TConcatParams(np.int16, 32, 256, 32, 128, 32, 128, 32, 128, 128),
        TConcatParams(np.float16, 16, 128, 16, 64, 16, 64, 16, 63, 64),
        TConcatParams(np.float32, 16, 64, 16, 32, 16, 32, 16, 31, 32),
        TConcatParams(np.int16, 32, 256, 32, 128, 32, 128, 32, 127, 128),
        TConcatParams(np.int16, 32, 192, 32, 128, 32, 128, 32, 128, 64),
        TConcatParams(np.float16, 16, 64, 16, 32, 16, 32, 16, 31, 32),
        TConcatParams(np.float32, 128, 64, 56, 32, 56, 32, 56, 32, 16),
        TConcatParams(np.int8, 128, 64, 56, 32, 56, 32, 56, 32, 16),
        TConcatParams(np.int8, 16, 64, 16, 32, 16, 32, 16, 31, 32),
        TConcatParams(np.int8, 32, 128, 32, 64, 32, 64, 32, 33, 31),
        TConcatParams(np.float32, 32, 128, 32, 64, 32, 64, 32, 33, 31),
    ]

    for param in case_params_list:
        case_name = generate_case_name(param)
        if not os.path.exists(case_name):
            os.makedirs(case_name)
        original_dir = os.getcwd()
        os.chdir(case_name)
        gen_golden_data(case_name, param)
        os.chdir(original_dir)

    indexed_cases = [
        ("TCONCATTest.case_idx_float_1x16448_src0_repeat_256_tail", np.float32, 1, 16448, 16448, 8, [(256 * 64 + 17, 0)], None, False),
        ("TCONCATTest.case_idx_float_1x16448_src1_repeat_256_tail", np.float32, 1, 16448, 8, 16448, [(8, 256 * 64 + 17)], None, False),
        ("TCONCATTest.case_dstidx_float_1x16448_src0_repeat_256_tail", np.float32, 1, 16448, 16448, 8, [(256 * 64 + 17, 0)], None, True),
        ("TCONCATTest.case_dstidx_float_1x16448_src1_repeat_256_tail", np.float32, 1, 16448, 8, 16448, [(8, 256 * 64 + 17)], None, True),
        ("TCONCATTest.case_dstidx_float_1x16512_src0_repeat_257_tail", np.float32, 1, 16512, 16512, 8, [(257 * 64 + 13, 5)], 7.5, True),
        ("TCONCATTest.case_dstidx_float_1x16512_clip_overflow", np.float32, 1, 16512, 16512, 8, [(20000, 5)], 7.5, True),
        (
            "TCONCATTest.case_dstidx_int8_16x128_nonzero_dst_odd_boundaries",
            np.int8,
            16,
            128,
            64,
            64,
            [(0, 0), (1, 0), (0, 1), (31, 0), (32, 0), (33, 0), (0, 31), (0, 32), (0, 33), (32, 1), (32, 31), (31, 1), (31, 31), (63, 0), (64, 63), (63, 64)],
            0x5A,
            True,
        ),
        ("TCONCATTest.case_dstidx_uint8_1x65600_src1_repeat_256_odd", np.uint8, 1, 65600, 32, 65600, [(32, 256 * 256 + 1)], 0xA5, True),
        ("TCONCATTest.case_dstidx_bf16_1x32896_src0_repeat_256_tail", np.uint16, 1, 32896, 32896, 16, [(256 * 128 + 19, 0)], 0x3F80, True),
    ]
    for case_name, dtype, rows, dst_w, src0_w, src1_w, pairs, sentinel, with_dst_idx in indexed_cases:
        os.makedirs(case_name, exist_ok=True)
        original_dir = os.getcwd()
        os.chdir(case_name)
        if np.issubdtype(dtype, np.integer):
            lo, hi = (1, 120) if dtype != np.uint16 else (1, 65000)
            input1 = np.random.randint(lo, hi, size=(rows, src0_w)).astype(dtype)
            input2 = np.random.randint(lo, hi, size=(rows, src1_w)).astype(dtype)
        else:
            input1 = np.random.uniform(-1000, 1000, size=(rows, src0_w)).astype(dtype)
            input2 = np.random.uniform(-1000, 1000, size=(rows, src1_w)).astype(dtype)
        src0_idx = np.zeros((rows, 8), dtype=np.int32)
        src1_idx = np.zeros((rows, 8), dtype=np.int32)
        dst_idx = np.zeros((rows, 8), dtype=np.int32)
        if sentinel is None:
            golden = np.zeros((rows, dst_w), dtype=dtype)
        else:
            dst_init = np.full((rows, dst_w), sentinel, dtype=dtype)
            dst_init.tofile("dst_init.bin")
            golden = dst_init.copy()
        for r, (n0, n1) in enumerate(pairs):
            src0_idx[r, 0] = n0 * 4
            src1_idx[r, 0] = n1 * 4
            c0 = min(n0, dst_w)
            c1 = min(n1, max(dst_w - c0, 0))
            golden[r, 0:c0] = input1[r, 0:c0]
            golden[r, c0:c0 + c1] = input2[r, 0:c1]
            dst_idx[r, 0] = (c0 + c1) * 4
        input1.tofile("input1.bin")
        input2.tofile("input2.bin")
        src0_idx.tofile("src0_idx.bin")
        src1_idx.tofile("src1_idx.bin")
        golden.tofile("golden.bin")
        if with_dst_idx:
            dst_idx.tofile("goldenIdx.bin")
        os.chdir(original_dir)

    # PIPE_V producer -> TCONCAT -> PIPE_V consumer hazard case
    hazard_case = "TCONCATTest.case_dstidx_float_8x64_pipe_v_hazard"
    os.makedirs(hazard_case, exist_ok=True)
    original_dir = os.getcwd()
    os.chdir(hazard_case)
    rows, dst_w, src0_w, src1_w = 8, 64, 32, 32
    input1 = np.random.uniform(-50, 50, size=(rows, src0_w)).astype(np.float32)
    input2 = np.random.uniform(50, 150, size=(rows, src1_w)).astype(np.float32)
    n0s = [0, 7, 8, 15, 16, 23, 24, 31]
    n1s = [5, 10, 15, 20, 25, 30, 32, 10]
    src0_idx = np.zeros((rows, 8), dtype=np.int32)
    src1_idx = np.zeros((rows, 8), dtype=np.int32)
    dst_idx = np.zeros((rows, 8), dtype=np.int32)
    golden = np.full((rows, dst_w), 10.0, dtype=np.float32)
    for r in range(rows):
        src0_idx[r, 0] = n0s[r] * 4
        src1_idx[r, 0] = n1s[r] * 4
        c0 = min(n0s[r] + 1, dst_w)
        c1 = min(n1s[r], max(dst_w - c0, 0))
        golden[r, 0:c0] = input1[r, 0:c0] + 1.0 + 10.0
        golden[r, c0:c0 + c1] = input2[r, 0:c1] + 2.0 + 10.0
        dst_idx[r, 0] = (c0 + c1) * 4 + 4
    input1.tofile("input1.bin")
    input2.tofile("input2.bin")
    src0_idx.tofile("src0_idx.bin")
    src1_idx.tofile("src1_idx.bin")
    golden.tofile("golden.bin")
    dst_idx.tofile("goldenIdx.bin")
    os.chdir(original_dir)
