#!/usr/bin/python3
# coding=utf-8
# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

import os

import numpy as np
from ml_dtypes import bfloat16, float8_e4m3fn

np.random.seed(2027)

GROUP_NUM = 32
MAX_E4M3 = 448.0


def fp32_to_fp8_element(data_abs_max, emax):
    data_abs_max = np.uint32(np.frombuffer(np.float32(data_abs_max).tobytes(), dtype=np.uint32)[0])
    exponent_b32 = (data_abs_max & 0x7F800000) >> 23
    if exponent_b32 == 0xFF:
        raise ValueError("inf/nan group max")
    e8m0 = exponent_b32 - emax
    scale_exp = 254 - e8m0
    scaling = np.frombuffer(np.uint32(scale_exp << 23).tobytes(), dtype=np.float32)[0]
    return e8m0, scaling


def fp32_maxes_to_fp8(data_abs_max, emax=8):
    e8m0s = []
    scalings = []
    for item in data_abs_max.reshape(-1):
        e8m0, scaling = fp32_to_fp8_element(item, emax=emax)
        e8m0s.append(e8m0)
        scalings.append(scaling)
    e8m0s = np.array(e8m0s).astype(np.uint8)
    scalings = np.array(scalings).astype(np.float32)
    return e8m0s, scalings


def scale_data(data_fp32, data_scaling, group_size=32):
    data_fp32_reshaped = data_fp32.reshape(-1, group_size)
    scaled_data = data_fp32_reshaped * data_scaling.reshape(-1, 1)
    data_scale_clipped = np.clip(scaled_data, -MAX_E4M3, MAX_E4M3)
    data_casted = data_scale_clipped.astype(float8_e4m3fn)
    return data_casted


def gen_case_tquant_gmax_bf16():
    m, k, n = 128, 128, 128
    # Integer-valued inputs: the fp32 matmul and the F322BF16 fixpipe
    # conversion are exact (|C| <= 2*2*128 = 512 is exactly representable in
    # bf16), so vec / gMax / exp / fp8 goldens are all bit-exact.
    x1_gm = np.random.randint(-2, 3, [m, k]).astype(bfloat16)
    x2_gm = np.random.randint(-2, 3, [k, n]).astype(bfloat16)

    c_f32 = np.matmul(x1_gm.astype(np.float32), x2_gm.astype(np.float32)).astype(np.float32)
    c_bf16 = c_f32.astype(bfloat16)  # FIXP F322BF16 consumer stream (exact)

    rows, cols = c_bf16.shape
    groups_per_row = cols // GROUP_NUM
    gmax_storage_cols = ((groups_per_row * 2 + 31) // 32) * 16  # 32B-padded bf16 row

    # GroupMax from the FIXP: abs + max per group of 32 on the bf16 stream.
    c_abs = np.abs(c_bf16.astype(np.float32))
    group_max = c_abs.reshape(rows, groups_per_row, GROUP_NUM).max(axis=2).astype(bfloat16)

    # gMax UB rows are 32B-padded with zeros by the FIXP; store the padded row.
    golden_gmax = np.zeros((rows, gmax_storage_cols), dtype=bfloat16)
    golden_gmax[:, :groups_per_row] = group_max

    # MXFP8 (OCP E4M3) stages 2-3 from the provided group max.
    e8m0, scaling = fp32_maxes_to_fp8(group_max.astype(np.float32), emax=8)
    golden_fp8 = scale_data(c_bf16.astype(np.float32), scaling, group_size=GROUP_NUM).reshape(rows, cols)

    # exp scratch rows are 32-B-strided (stage-2 exp row stores are 32-B-aligned
    # VSTs); tail lanes stay zero from the kernel's zero-init.
    exp_stride = 32
    golden_exp = np.zeros((rows, exp_stride), dtype=np.uint8)
    golden_exp[:, :groups_per_row] = e8m0.reshape(rows, groups_per_row)

    golden_vec = c_bf16
    print(f"golden_vec shape: {golden_vec.shape}")
    print(f"golden_gmax shape: {golden_gmax.shape}")
    print(f"golden_fp8 shape: {golden_fp8.shape}")
    print(f"golden_exp shape: {golden_exp.shape}")

    x1_gm.tofile("./x1_gm.bin")
    x2_gm.tofile("./x2_gm.bin")
    golden_vec.tofile("./golden_vec.bin")
    golden_gmax.tofile("./golden_gmax.bin")
    golden_fp8.view(np.uint8).tofile("./golden_fp8.bin")
    golden_exp.tofile("./golden_exp.bin")


def _run_case(case_name, gen_fn):
    if not os.path.exists(case_name):
        os.makedirs(case_name)
    original_dir = os.getcwd()
    os.chdir(case_name)
    gen_fn()
    os.chdir(original_dir)


if __name__ == "__main__":
    _run_case("TQuantGMaxTest.case_tquant_gmax_bf16_mxfp8_128_128_128", gen_case_tquant_gmax_bf16)
