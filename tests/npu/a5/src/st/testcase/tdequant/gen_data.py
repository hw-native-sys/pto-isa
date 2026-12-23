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
try:
    import ml_dtypes
except ImportError:
    ml_dtypes = None
np.random.seed(23)


def gen_golden_data(param):
    src_type = param.src_type
    dst_type = param.dst_type
    flag = param.flag
    row = param.row
    col = param.col
    valid_row = param.valid_row
    valid_col = param.valid_col
    value_max = 100
    value_min = -100

    input_arr = np.random.uniform(low=value_min, high=value_max, size=(row, col)).astype(src_type)
    temp_arr = input_arr.astype(dst_type)
    scale_arr = np.random.uniform(low=value_min, high=value_max, size=(row, 1)).astype(dst_type)
    offset_arr = np.random.uniform(low=value_min, high=value_max, size=(row, 1)).astype(dst_type)
    output_arr = np.zeros((row, col), dtype=dst_type)

    if flag:
        for i in range(valid_row):
            offset_arr[i, :] = 0

    for i in range(valid_row):
        for j in range(valid_col):
            output_arr[i, j] = (temp_arr[i, j] - offset_arr[i, 0]) * scale_arr[i, 0]

    input_arr.tofile('input.bin')
    scale_arr.tofile('scale.bin')
    offset_arr.tofile('offset.bin')
    output_arr.tofile('golden.bin')


class TDequantParams:
    def __init__(self, name, src_type, dst_type, flag, row, col, valid_row, valid_col):
        self.name = name
        self.src_type = src_type
        self.dst_type = dst_type
        self.flag = flag
        self.row = row
        self.col = col
        self.valid_row = valid_row
        self.valid_col = valid_col

def _e8m0_to_f32_ocp(e8m0_u8):
    bits = e8m0_u8.astype(np.uint32) << 23
    special = (e8m0_u8 == 0) | (e8m0_u8 == 255)
    bits = np.where(special, bits | np.uint32(0x00400000), bits)
    return bits.view(np.float32).copy()


def _f32_to_bf16_u16_rne(arr_f32):
    if ml_dtypes is not None:
        return arr_f32.astype(ml_dtypes.bfloat16).view(np.uint16)
    u = arr_f32.view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = np.where(np.isnan(arr_f32), u | np.uint32(0x00400000), u + rounding_bias)
    return (rounded >> 16).astype(np.uint16)


def _decode_f8e4m3fn_u8(x_u8):
    if ml_dtypes is not None:
        return x_u8.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    s = ((x_u8 >> 7) & 1).astype(np.uint32)
    e = ((x_u8 >> 3) & 0xF).astype(np.uint32)
    m = (x_u8 & 0x7).astype(np.uint32)
    out = np.zeros_like(x_u8, dtype=np.float32)
    is_nan = (e == 0xF) & (m == 0x7)
    is_sub = (e == 0) & (m != 0)
    is_norm = (e != 0) & (~is_nan)
    norm_bits = (s << 31) | ((e + 120) << 23) | (m << 20)
    out[is_norm] = norm_bits[is_norm].view(np.float32)
    sub_val = m[is_sub].astype(np.float32) * (1.0 / 512.0)
    out[is_sub] = np.where(s[is_sub] != 0, -sub_val, sub_val)
    zero_bits = s << 31
    is_zero = (e == 0) & (m == 0)
    out[is_zero] = zero_bits[is_zero].view(np.float32)
    nan_bits = (s << 31) | np.uint32(0x7FC00000)
    out[is_nan] = nan_bits[is_nan].view(np.float32)
    return out


_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def gen_mx_dequant_data(name, is_fp4, out_bf16, rows, cols, special_e8m0=False):
    rng = np.random.default_rng(2026)
    mx_block = 32
    scales_per_row = cols // mx_block
    scale_e8m0 = rng.integers(120, 136, size=(rows, scales_per_row), dtype=np.uint8)
    if special_e8m0:
        scale_e8m0[0, 0] = 0x00
        scale_e8m0[0, 1] = 0xFF
        scale_e8m0[1, 0] = 0x01
        scale_e8m0[1, 1] = 0xFE
    scale_f32 = _e8m0_to_f32_ocp(scale_e8m0)
    scale_rep = np.repeat(scale_f32, mx_block, axis=1)
    if not is_fp4:
        if ml_dtypes is not None:
            x_u8 = rng.uniform(-400.0, 400.0, size=(rows, cols)).astype(np.float32).astype(
                ml_dtypes.float8_e4m3fn
            ).view(np.uint8)
        else:
            x_u8 = rng.integers(0, 256, size=(rows, cols), dtype=np.uint8)
            x_u8 = np.where((x_u8 & 0x7F) == 0x7F, np.uint8(0x7E), x_u8)
        if special_e8m0:
            x_u8[0, :32] = np.arange(32, dtype=np.uint8)
            x_u8[0, 32:64] = np.uint8(0x38)  # 1.0 * NaN -> NaN
        x_f32 = _decode_f8e4m3fn_u8(x_u8)
        y_f32 = (x_f32 * scale_rep).astype(np.float32)
        src_bytes = x_u8.reshape(-1)
    else:
        codes = rng.integers(0, 16, size=(rows, cols), dtype=np.uint8)
        if special_e8m0:
            codes[0, :32] = (np.arange(32, dtype=np.uint8) & 0xF)
            codes[0, 32:64] = np.uint8(0x2)  # 1.0 * NaN -> NaN
        packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
        v_f32 = _E2M1_LUT[codes]
        y_f32 = (v_f32 * scale_rep).astype(np.float32)
        src_bytes = packed.reshape(-1)

    if out_bf16:
        golden = _f32_to_bf16_u16_rne(y_f32).reshape(-1)
    else:
        golden = y_f32.reshape(-1)
    src_bytes.tofile('input.bin')
    scale_e8m0.reshape(-1).tofile('scale.bin')
    golden.tofile('golden.bin')


if __name__ == "__main__":
    case_params_list = [
        TDequantParams("TDEQUANTTest.case1", np.int16, np.float32, True, 64, 64, 64, 64),
        TDequantParams("TDEQUANTTest.case2", np.int16, np.float32, False, 128, 128, 64, 64),
        TDequantParams("TDEQUANTTest.case3", np.int16, np.float32, False, 128, 128, 63, 63),
        TDequantParams("TDEQUANTTest.case4", np.int8, np.float32, True, 64, 64, 64, 64),
        TDequantParams("TDEQUANTTest.case5", np.int8, np.float32, False, 128, 128, 64, 64),
        TDequantParams("TDEQUANTTest.case6", np.int8, np.float32, False, 128, 128, 63, 63),
        TDequantParams("TDEQUANTTest.case7", np.int16, np.float32, True, 51, 112, 51, 112),
    ]

    for _, case in enumerate(case_params_list):
        if not os.path.exists(case.name):
            os.makedirs(case.name)
        original_dir = os.getcwd()
        os.chdir(case.name)
        gen_golden_data(case)
        os.chdir(original_dir)

    mx_cases = [
        ("TDEQUANTTest.case_mxfp8_fp32_128x128", False, False, 128, 128, False),
        ("TDEQUANTTest.case_mxfp8_bf16_128x128", False, True, 128, 128, False),
        ("TDEQUANTTest.case_mxfp8_ocp_special_fp32_64x128", False, False, 64, 128, True),
        ("TDEQUANTTest.case_mxfp4_bf16_128x128", True, True, 128, 128, False),
        ("TDEQUANTTest.case_mxfp4_fp32_128x128", True, False, 128, 128, False),
        ("TDEQUANTTest.case_mxfp4_ocp_special_bf16_64x128", True, True, 64, 128, True),
        ("TDEQUANTTest.case_mxfp4_typed_bf16_128x128", True, True, 128, 128, False),
        ("TDEQUANTTest.case_mxfp4_fp32_3x128", True, False, 3, 128, False),
        ("TDEQUANTTest.case_mxfp8_exp2d_fp32_3x128", False, False, 3, 128, False),
    ]
    for name, is_fp4, out_bf16, rows, cols, special_e8m0 in mx_cases:
        os.makedirs(name, exist_ok=True)
        original_dir = os.getcwd()
        os.chdir(name)
        gen_mx_dequant_data(name, is_fp4, out_bf16, rows, cols, special_e8m0)
        os.chdir(original_dir)

    for case in (
        TDequantParams("TDEQUANTTest.case8", np.int16, np.float32, False, 64, 128, 64, 128),
        TDequantParams("TDEQUANTTest.case9", np.int8, np.float32, False, 64, 128, 64, 128),
    ):
        os.makedirs(case.name, exist_ok=True)
        original_dir = os.getcwd()
        os.chdir(case.name)
        gen_golden_data(case)
        os.chdir(original_dir)
