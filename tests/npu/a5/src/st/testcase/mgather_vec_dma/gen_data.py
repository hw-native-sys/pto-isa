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

from pathlib import Path

import numpy as np


TABLE_ROWS = 79
GUARD_BYTES = 32
INACTIVE_ROW = (1 << 32) - 1

# Both payloads exercise ascending, descending and repeated row IDs,
# the first and last table rows, and large jumps.
FULL = [
    7,
    47,
    62,
    4,
    13,
    13,
    0,
    78,
    29,
    61,
    35,
    33,
    18,
    24,
    71,
    8,
    15,
    16,
    44,
    10,
    67,
    66,
    36,
    51,
    31,
    25,
    74,
    74,
    21,
    22,
    77,
    1,
]


def make_records(payload, rows):
    rng = np.random.default_rng(2026)
    if payload == "fp4":
        # 512 packed FP4 values and 32 one-byte block scales.
        fp4 = rng.integers(0, 256, size=(rows, 256), dtype=np.uint8)
        scales = rng.integers(122, 133, size=(rows, 32), dtype=np.uint8)
        return np.concatenate((fp4, scales), axis=1)
    # Store finite BF16 bit patterns. The kernel uses bfloat16_t.
    values = rng.integers(0x3C00, 0x4100, size=(rows, 512), dtype=np.uint16)
    sign = rng.integers(0, 2, size=values.shape, dtype=np.uint16) << 15
    return (values | sign).astype("<u2").view(np.uint8)


def generate_scalar_gm(payload):
    root = Path(f"mgather_vec_dma_{payload}_scalar_gm")
    root.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    pages = rng.permutation(64).astype("<u4")
    records = make_records(payload, len(pages) * 32)
    logical = rng.permutation(len(records))[:1024].astype("<u4")
    # Direct and paged lookups select the same physical rows in the same logical order.
    physical = pages[logical // 32] * 32 + logical % 32
    records.tofile(root / "table.bin")
    physical.astype("<u4").tofile(root / "direct.bin")
    np.concatenate((logical, pages)).astype("<u4").tofile(root / "paged.bin")
    records[physical].tofile(root / "golden.bin")


def generate(payload, rows):
    # Vary each group so reusing the previous vector or half-vector fails the output check.
    indices = [(FULL[i % len(FULL)] + i // len(FULL)) % TABLE_ROWS for i in range(rows)]
    root = Path(f"mgather_vec_dma_{payload}_{rows}")
    root.mkdir(exist_ok=True)
    records = make_records(payload, TABLE_ROWS)
    record_bytes = records.shape[1]

    source_guard = bytes([0xDB]) * GUARD_BYTES
    (root / "table.bin").write_bytes(source_guard + records.tobytes() + source_guard)
    initial = np.full((rows, record_bytes), 0xA5, dtype=np.uint8)
    pre_guard = bytes([0x6D]) * GUARD_BYTES
    post_guard = bytes([0xA7]) * GUARD_BYTES

    def store_guarded(name, data):
        (root / name).write_bytes(pre_guard + data.tobytes() + post_guard)

    store_guarded("initial.bin", initial)
    store_guarded("golden_ordered.bin", records[indices])

    # Invalid physical padding is copied into UB outside the valid length.
    ids = np.full((rows + 7) // 8 * 8, INACTIVE_ROW, dtype="<u4")
    ids[:rows] = indices
    ids.tofile(root / "row_ids.bin")
    offsets = np.full((rows + 3) // 4 * 4, -32, dtype="<i8")
    offsets[:rows] = np.asarray(indices, dtype="<i8") * record_bytes
    offsets.tofile(root / "offsets.bin")
    if rows > len(FULL):
        return

    # The paired fixture exercises one valid selection in each pair position and two invalid selections.
    if rows % 2:
        indices[8:14] = [-1, 61, 35, TABLE_ROWS, -1, TABLE_ROWS]
    np.asarray(indices, dtype="<i4").tofile(root / "paired_ids.bin")

    paired_rows = initial.copy()
    pairs = (rows + 1) // 2
    metadata = np.zeros((2, (pairs + 3) // 4 * 4), dtype="<u8")
    for dst in range(0, rows, 2):
        pair = indices[dst : dst + 2]
        valid = [src for src in pair if 0 <= src < TABLE_ROWS]
        control = record_bytes << 40
        if valid:
            first, last = min(valid), max(valid)
            reverse = len(valid) == 2 and valid[0] > valid[1]
            paired_rows[dst] = records[first]
            if len(pair) == 2:
                paired_rows[dst + 1] = records[last]
            metadata[0, dst // 2] = first * record_bytes
            control |= (last - first) * record_bytes | (int(reverse) << 62) | (1 << 63)
        metadata[1, dst // 2] = control

    store_guarded("golden_paired.bin", paired_rows)
    metadata.tofile(root / "pairs.bin")


if __name__ == "__main__":
    for payload in ("fp4", "bf16"):
        generate_scalar_gm(payload)
        for rows in (31, 32):
            generate(payload, rows)
    for rows in (64, 65, 160):
        generate("fp4", rows)
