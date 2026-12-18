#!/usr/bin/env python3
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate Dispatch outputs and expert routing against the original inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def decode(src, key):
    entry = src["files"][key]
    path = src["_root"] / entry["file"]
    raw = path.read_bytes()
    if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise AssertionError(f"Source file changed: {path.name}")
    if key == "topk_idx":
        dtype = {"torch.int32": np.int32, "torch.int64": np.int64}[entry["dtype"]]
    else:
        dtype = {"x": np.uint8, "scales": np.float32, "weights": np.float32}[key]
    return np.frombuffer(raw, dtype=dtype).reshape(entry["shape"])


def read(out, name, dtype):
    p = out / name
    if not p.is_file():
        raise AssertionError(f"Missing output: {p}")
    return np.fromfile(str(p), dtype=dtype)


def check_fp32_copy(actual, expected, field, rank):
    if not np.all(np.isfinite(expected)):
        raise AssertionError(f"Non-finite input {field}")
    if not np.array_equal(actual.view(np.uint32), expected.view(np.uint32)):
        raise AssertionError(f"Dispatch {field} mismatch on rank {rank}")


def validate_issue_outputs(out, prefix, ids):
    """Validate the compact Dispatch slot table."""
    m = ids.shape[0]
    slots = read(out, prefix + "dst_buffer_slot_idx.bin", np.int32)
    expected = np.full((8, m + 1), -1, dtype=np.int32)
    for peer in range(8):
        tokens = np.flatnonzero(np.any(ids // 32 == peer, axis=1))
        expected[peer, 0] = len(tokens)
        expected[peer, 1 : 1 + len(tokens)] = tokens
    if not np.array_equal(slots, expected.ravel()):
        raise AssertionError("dst_buffer_slot_idx shape/count/IDs/sentinel mismatch")


def validate(case_dir, actual_dir):
    case = json.loads((case_dir / "case.json").read_text())
    if case["world_size"] != 8 or case["experts"] != 256 or case["topk"] != 6 or case["dtype"] != "fp8":
        raise AssertionError("Expected EP8 E256 TopK6 FP8 input")
    sources = case["ranks"]
    H = case["hidden"]
    K = case["topk"]
    for s in sources:
        s["_root"] = case_dir
    ins = [{f: decode(s, f) for f in ("x", "scales", "weights", "topk_idx")} for s in sources]
    overall_rows = 0
    for rank in range(8):
        prefix = f"rank{rank}_"
        validate_issue_outputs(actual_dir, prefix, ins[rank]["topk_idx"])
        exp = []
        for src in range(8):
            ids = ins[src]["topk_idx"]
            for t in range(ids.shape[0]):
                for k in range(K):
                    e = int(ids[t, k])
                    if rank * 32 <= e < (rank + 1) * 32:
                        exp.append((src, t, k, e))
        expected = set((r, t, k) for r, t, k, _ in exp)
        if len(expected) != len(exp):
            raise AssertionError("repeated source route")
        A = len(exp)
        meta = read(actual_dir, prefix + "recv_src_metadata.bin", np.int32)
        if meta.size != A * 5:
            raise AssertionError("Metadata shape mismatch")
        meta = meta.reshape(A, 5)
        cnt = read(actual_dir, prefix + "num_recv_tokens_per_expert.bin", np.int64)
        if len(cnt) != 32:
            raise AssertionError("Expert count shape")
        expected_hist = np.bincount([e - rank * 32 for _, _, _, e in exp], minlength=32)
        expert_offsets = np.concatenate(([0], np.cumsum(expected_hist)))
        if not np.array_equal(cnt, expected_hist):
            raise AssertionError("Expert hits")
        offsets = read(actual_dir, prefix + "recv_rank_offsets.bin", np.int32)
        if offsets.size != 9:
            raise AssertionError("Offsets size")
        if not np.array_equal(
            offsets, np.array([0] + [sum(1 for r, _, _, _ in exp if r < i) for i in range(1, 9)], dtype=np.int32)
        ):
            raise AssertionError("RankOffsets incorrect")
        recvbytes = read(actual_dir, prefix + "recv_x.bin", np.uint8)
        if recvbytes.size != A * H:
            raise AssertionError("Token shape mismatch")
        recvbytes = recvbytes.reshape(A, H)
        weights = read(actual_dir, prefix + "recv_topk_weights.bin", np.float32)
        if len(weights) != A:
            raise AssertionError("Weight shape mismatch")
        scols = H // 128
        scales = read(actual_dir, prefix + "recv_scales.bin", np.float32)
        if len(scales) != A * scols:
            raise AssertionError("Scale shape mismatch")
        scales = scales.reshape(A, scols)
        visited = set()
        rows = set()
        order = []
        token_slots = {}  # One source token must use exactly one receive slot.
        reverse_slots = {}  # One source slot must identify one unique token.
        for sr, t, k, slot, row in meta:
            if not (
                0 <= sr < 8
                and 0 <= t < ins[sr]["x"].shape[0]
                and 0 <= k < K
                and 0 <= row < A
                and 0 <= slot < case["capacity"]
            ):
                raise AssertionError("Metadata index invalid")
            key = (int(sr), int(t), int(k))
            if key not in expected or key in visited or row in rows:
                raise AssertionError("Missing/duplicate/wrong routing")
            expert = int(ins[sr]["topk_idx"][t, k]) - rank * 32
            if not expert_offsets[expert] <= row < expert_offsets[expert + 1]:
                raise AssertionError(f"Output row {row} belongs to wrong expert on rank {rank}, expected {expert}")
            visited.add(key)
            rows.add(int(row))
            order.append((int(sr), int(row)))
            token_key = (int(sr), int(t))
            slot_key = (int(sr), int(slot))
            if token_key in token_slots and token_slots[token_key] != int(slot):
                raise AssertionError("One token has multiple receive slots")
            if slot_key in reverse_slots and reverse_slots[slot_key] != int(t):
                raise AssertionError("One receive slot refers to different tokens")
            token_slots[token_key] = int(slot)
            reverse_slots[slot_key] = int(t)
        # Dispatch copies the original bit patterns, including signed zeros.
        for src in range(8):
            source_rows = meta[meta[:, 0] == src]
            for base in range(0, len(source_rows), 512):
                batch = source_rows[base : base + 512]
                t, k, row = batch[:, 1], batch[:, 2], batch[:, 4]
                actual_x = recvbytes[row]
                expected_x = ins[src]["x"][t].view(np.uint8)
                if np.any((expected_x & 127) == 127):
                    raise AssertionError("Non-finite FP8 input")
                if not np.array_equal(actual_x, expected_x):
                    raise AssertionError(f"Dispatch FP8 token mismatch on rank {rank}")
                check_fp32_copy(weights[row], ins[src]["weights"][t, k], "weights", rank)
                check_fp32_copy(scales[row], ins[src]["scales"][t], "scales", rank)
        if visited != expected or len(rows) != A or order != sorted(order):
            raise AssertionError("Output rows or metadata ordering invalid")
        # Compact slots are per source rank, contiguous from zero.
        unique_per_src = []
        for src in range(8):
            tokens = {t for r, t in token_slots if r == src}
            mapping = {slot for (r, t), slot in token_slots.items() if r == src}
            if mapping != set(range(len(tokens))):
                raise AssertionError("Source slot indices are not a compact 0..N-1 range")
            unique_per_src.append(len(tokens))
        counts = read(actual_dir, prefix + "num_recv_tokens_per_rank.bin", np.int32)
        if not np.array_equal(counts, np.array(unique_per_src, dtype=np.int32)):
            raise AssertionError("Per-source unique counts differ from routes")
        ends = read(actual_dir, prefix + "slot_ends.bin", np.int32)
        rowids = read(actual_dir, prefix + "slot_row_ids.bin", np.int32)
        if len(ends) < sum(unique_per_src) or len(rowids) < A:
            raise AssertionError("CSR capacity too small")
        # CSR references metadata row IDs, in original TopK order.
        grouped = {}
        for mrow, (r, t, k, s, row) in enumerate(meta):
            grouped.setdefault((int(r), int(s)), []).append((int(k), mrow))
        global_slot = 0
        cursor = 0
        for src in range(8):
            for slot in range(unique_per_src[src]):
                found = [mid for _, mid in sorted(grouped.get((src, slot), []))]
                stop = int(ends[global_slot])
                if stop < cursor or stop - cursor != len(found) or stop > A:
                    raise AssertionError("CSR slot end invalid")
                if rowids[cursor:stop].tolist() != found:
                    raise AssertionError("CSR slot row list differs from metadata")
                cursor = stop
                global_slot += 1
        if cursor != A:
            raise AssertionError("CSR does not cover all expanded output rows")
        local = read(actual_dir, prefix + "local_recv_index.bin", np.int32)
        m = ins[rank]["topk_idx"].shape[0]
        if len(local) < m * K:
            raise AssertionError("Local reverse index too small")
        local = local[: m * K].reshape(m, K)
        expected_local = np.full((m, K), -1, dtype=np.int32)
        for r, t, k, sl, row in meta:
            if r == rank:
                expected_local[t, k] = row
        if not np.array_equal(local, expected_local):
            raise AssertionError("Local reverse index incorrect")
        overall_rows += A
    print(f"[dispatch] PASS EP8 rows={overall_rows}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("all", "dispatch"), default="all")
    a = p.parse_args()
    build = Path(__file__).resolve().parents[1] / "build"
    validate(build / "fixture", build / "actual" / a.mode)
