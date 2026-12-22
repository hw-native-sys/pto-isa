# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Numerical inputs and independent checks for the one-level-arch test drivers."""

import numpy as np
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace


def prepare(bench, case, folder, module):
    numeric = case["numeric"]
    kind = numeric["oracle"]
    settings = dict(a.split("=", 1) for a in case["args"])
    suite = bench / "test" / case["suite"]
    rng = np.random.default_rng(298)
    if kind == "transpose_simt":
        shape = numeric["shape"]
        return np.arange(np.prod(shape), dtype="<i4").reshape(shape).transpose(numeric["perm"])
    if kind == "qli":
        subprocess.run(
            [
                sys.executable,
                suite / "src/gen_qli_golden.py",
                "--mode",
                "gen",
                "--outdir",
                folder,
                "--sq",
                settings["Sq"],
                "--skv",
                settings["Skv"],
                "--topk",
                settings["topk"],
            ],
            check=True,
        )
        return None
    if kind == "qsmla":
        impl = settings["IMPL"]
        variant = ("csa" if impl == "csa_v3_3_3_4pe" else impl.removesuffix("_tadd_4pe")) + "_small"
        subprocess.run(
            [sys.executable, suite / "qsmla_cases.py", "--case", variant, "--dtype", "HIF8", "--output-root", folder],
            check=True,
        )
        files = folder / variant
        if impl == "csa_v3_3_3_4pe":
            subprocess.run(
                [
                    sys.executable,
                    suite / "gen_pa_bbnd_data.py",
                    "--data-dir",
                    files,
                    "--b",
                    settings["B"],
                    "--s2",
                    settings["s2"],
                    "--cmp-s2",
                    settings["cmp_s2"],
                    "--n2",
                    settings["N2"],
                    "--d",
                    settings["D"],
                    "--ext",
                    "hif8",
                ],
                check=True,
            )
        for path in files.glob("*.bin"):
            shutil.move(path, folder / path.name)
        return np.fromfile(folder / "golden.fp32.bin", dtype="<f4")
    if kind == "transpose_u16":
        shape = numeric.get("shape", [64, 64])
        axes = numeric.get("perm", [1, 0])
        values = rng.integers(0, 65536, shape, dtype="<u2")
        values.tofile(folder / "input.bin")
        return values.transpose(axes)
    if kind == "argmax":
        dtype = numeric["source_dtype"]
        shape = numeric["shape"]
        if dtype == "<i4":
            values = rng.integers(-1_000_000, 1_000_000, shape, dtype=dtype)
        else:
            values = rng.uniform(-1, 1, shape).astype("<f4")
        if numeric.get("edge_rows"):
            values[0] = -0.5
            values[0, [5, shape[1] // 2 + 5]] = 2
            values[1, 40:42] = [np.inf, np.nan]
            values[2] = 0
            values[2, 3] = -0.0
            values[3] = 0.25
            values[3, 7] = np.array([0xFFC00000], dtype="<u4").view("<f4")[0]
            values[4] = np.finfo("f4").min
        if dtype == "bf16":
            bits = (values.view("<u4") >> 16).astype("<u2")
            bits.tofile(folder / "input.bin")
            values = (bits.astype("<u4") << 16).view("<f4")
        else:
            values.tofile(folder / "input.bin")
        return np.argmax(values, axis=1).astype(numeric["dtype"])
    if kind in ("gm_atom_dup", "topk_tiled", "histogram_cumsum_m32", "mxquant"):
        ref = module(suite / "src" / f"run_{kind}_check.py", kind)
        if kind == "gm_atom_dup":
            np.array([ref.CHUNKS], dtype="<i4").tofile(folder / "chunks.bin")
            return np.tile(np.arange(ref.CHUNKS * ref.LANE, dtype="<i4"), ref.THREADS)
        if kind == "histogram_cumsum_m32":
            rows = ref.make_hist(12345)
            np.asarray(rows, dtype="<i4").tofile(folder / "hist.bin")
            return np.array([ref.golden_suffix(r[: ref.BINS]) + [0] * ref.PAD for r in rows], dtype="<i4")
        if kind == "topk_tiled":
            values = ref.make_input(12345)
            np.array(values, dtype="<f4").tofile(folder / "input.bin")
            np.array(ref.STARTS, dtype="<i4").tofile(folder / "starts.bin")
            np.array(ref.ENDS, dtype="<i4").tofile(folder / "ends.bin")
            np.array([ref.BATCH, ref.TOTAL_LEN, ref.TOPK], dtype="<i8").tofile(folder / "shape.bin")
            return np.array([ref.golden_topk(values, r) for r in range(ref.BATCH)], dtype="<i4")
        (folder / "input.bin").write_bytes(ref.make_input(ref.ROWS, ref.COLS, 12345))
        return None
    if kind == "hif4_l1":
        ref = module(suite / "src/check_hif4_l1.py", kind)
        a = rng.integers(-4, 5, (128, 256)).astype("<f4") / 8
        b = rng.integers(-4, 5, (64, 256)).astype("<f4") / 8
        if numeric["variant"] == "boundaries":
            a.fill(0)
            levels = np.r_[np.arange(15) / 8, -1.75].astype("<f4")
            for r in range(128):
                a[r, :64] = np.tile(levels, 4) * (-1 if r % 2 else 1) * 2.0 ** (r % 24 - 12)
            a[0] = 0
            a[1, :64] = 2.0**-50
            a[2, :64] = 2.0**-48
            b = np.eye(64, 256, dtype="<f4")
        elif numeric["variant"] == "zero":
            a.fill(0)
            b.fill(0)
        a.tofile(folder / "src0.bin")
        b.tofile(folder / "src1.bin")
        payload, scales = ref.reference(a, b)
        np.save(folder / "scale-golden.npy", scales)
        return payload
    sq, skv = int(settings["Sq"]), int(settings["Skv"])
    qd, vd = int(settings.get("QD", 128)), int(settings.get("VD", 128))
    if kind == "fa_hif4":
        ref = module(suite / "src/check_hif4_fa.py", kind)
        q, qs, qf = ref.inputs(sq, qd, rng, 0xB4)
        k, ks, kf = ref.inputs(skv, qd, rng, 0xB4)
        v, vs, vf = ref.inputs(vd, skv, rng, 0xBC)
        for name, payload in (("q", q), ("k", k), ("v", v), ("q_scale", qs), ("k_scale", ks), ("v_scale", vs)):
            payload.tofile(folder / f"src{name}.bin")
        logits = (qf @ kf.T) / np.sqrt(qd)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (probs / probs.sum(axis=1, keepdims=True)) @ vf.T
    if kind == "fa_algd":
        ref = module(suite / "src/gfrun_fa_algD.py", kind)
        q, k, v = ref.generate(folder, sq, skv, 123)
        matched, _ = ref.reference(q, k, v)
        return matched
    name = {"fa_dense": "gfrun_fa", "fa_mxfp4": "gfrun_fa_mxfp4"}[kind]
    ref = module(suite / "src" / (name + ".py"), kind)
    ref.COMPARE_ROOT = folder.parent
    cfg = dict(Sq=sq, Skv=skv, QD=qd, VD=vd, Cube=settings["FA_MODE"].split("_")[0], name=folder.name)
    # Algorithm C feeds the unscaled QK product directly into the row and group maxima.
    unscaled_qk = settings["TESTCASE"] == "fa_lowp_algC_final"
    options = SimpleNamespace(seed=123, input_scale=0.1, compare_root=folder.parent, unscaled_qk=unscaled_qk)
    _, golden = ref.prepare_case(cfg, options)
    return golden


def embedded_assembly(bench, case, data):
    if case["numeric"]["oracle"] == "qli":
        source = bench / "test/solution/qli/src/qli_check_data.s"
        return source.read_text().replace('"compare/current/', '"' + str(data) + "/")
    # Match the target's QSMLA input section, exported symbol names and page alignment.
    pieces = ['.section .qsmla_input,"a",@progbits']
    for path in sorted(Path(data).glob("*.bin")):
        if path.name.startswith(("golden", "dump")):
            continue
        symbol = "_binary_" + path.stem.replace(".", "_")
        pieces.extend(
            [
                ".balign 4096",
                f".global {symbol}_start",
                f"{symbol}_start:",
                f'.incbin "{path}"',
                f".global {symbol}_end",
                f"{symbol}_end:",
                f".global {symbol}_size",
                f".equ {symbol}_size, .-{symbol}_start",
            ]
        )
    return "\n".join(pieces) + "\n"


def check(case, folder):
    numeric = case["numeric"]
    kind = numeric.get("oracle")
    outfile = folder / numeric["output_name"]
    if not outfile.is_file():
        return "OUTPUT_MISSING", {"missing": outfile.name}
    if kind == "qli":
        settings = dict(a.split("=", 1) for a in case["args"])
        sq, skv, topk = (int(settings[k]) for k in ("Sq", "Skv", "topk"))
        if outfile.stat().st_size != sq * (skv + topk) * 4:
            return "NUMERIC_FAIL", {"bytes": outfile.stat().st_size}
        scores = np.fromfile(outfile, dtype="<f4", count=sq * skv)
        indices = np.fromfile(outfile, dtype="<i4", offset=scores.nbytes).reshape(sq, topk)
        ref = np.fromfile(folder / "reference_scores.bin", dtype="<f4")
        ref_idx = np.fromfile(folder / "reference_indices.bin", dtype="<i4").reshape(sq, topk)
        norm = np.linalg.norm(scores) * np.linalg.norm(ref)
        cos = float(np.dot(scores, ref) / norm) if norm else 0.0
        rows_ok = sum(np.array_equal(np.sort(a), np.sort(b)) for a, b in zip(indices, ref_idx))
        ok = np.isfinite(scores).all() and cos > 0.99 and rows_ok == sq
        return ("NUMERIC_PASS" if ok else "NUMERIC_FAIL"), dict(
            cosine=cos, topk_rows=int(rows_ok), rows=sq, max_abs=float(np.max(np.abs(scores - ref)))
        )

    def matches(left, right, size=None):
        a, b = folder / left, folder / right
        return (
            a.is_file()
            and b.is_file()
            and (size is None or a.stat().st_size == size)
            and a.read_bytes() == b.read_bytes()
        )

    if kind == "mxquant":
        checks = {
            a: matches(a, b, size)
            for a, b, size in (
                ("input_readback.bin", "input.bin", 512 * 256 * 2),
                ("output.bin", "golden_output.bin", 512 * 256),
                ("scale_output.bin", "golden_scales.bin", 512 * 256 // 32),
            )
        }
        ok = all(checks.values()) and all(
            any((folder / f).read_bytes()) for f in ("golden_output.bin", "golden_scales.bin")
        )
        return ("NUMERIC_PASS" if ok else "NUMERIC_FAIL"), dict(passed=ok, checks=checks)
    dtype = numeric["dtype"]
    actual = np.fromfile(outfile, dtype="<u2" if dtype == "bf16" else dtype)
    if dtype == "bf16":
        actual = (actual.astype("<u4") << 16).view("<f4")
    golden = np.load(folder / "golden.npy").reshape(-1)
    checks = {}
    if kind == "hif4_l1":
        sf = folder / "scale.bin"
        checks["scale.bin"] = sf.is_file() and np.array_equal(
            np.fromfile(sf, dtype="u1"), np.load(folder / "scale-golden.npy")
        )
    elif kind == "gm_atom_dup":
        cf = folder / "counter.bin"
        cs = np.fromfile(cf, dtype="<i4") if cf.is_file() else np.array([])
        checks["counter.bin"] = bool(cs.size == 128 and (cs[::32] == 2048).all())
        if actual.size == 8192:
            actual = np.sort(actual.reshape(4, -1), axis=1).reshape(-1)
    elif kind == "topk_tiled":
        checks["input_readback.bin"] = matches("input_readback.bin", "input.bin")
        ef = folder / "errors.bin"
        checks["errors.bin"] = ef.is_file() and ef.read_bytes() == bytes(4 * 4)
        if actual.size == 4 * 512:
            actual = np.sort(actual.reshape(4, -1), axis=1).reshape(-1)
    elif kind == "fa_algd":
        checks.update(
            {
                p.stem: matches(p.stem + "_readback.bin", p.name)
                for p in folder.glob("src*.bin")
                if "_readback" not in p.stem
            }
        )
    ok = (
        actual.shape == golden.shape
        and np.allclose(actual, golden, atol=numeric["atol"], rtol=numeric["rtol"])
        and all(checks.values())
    )
    result = dict(
        actual_elements=actual.size,
        golden_elements=golden.size,
        atol=numeric["atol"],
        rtol=numeric["rtol"],
        passed=bool(ok),
        checks=checks,
    )
    if actual.shape == golden.shape:
        result["max_abs"] = float(np.max(np.abs(actual.astype("f8") - golden.astype("f8"))))
    return ("NUMERIC_PASS" if ok else "NUMERIC_FAIL"), result
