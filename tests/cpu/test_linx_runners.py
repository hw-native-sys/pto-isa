#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unit tests for the SuperNPUBench PTO-C host migration and runner harness."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HARNESS = Path(__file__).with_name("linx_supernpubench")
sys.path.insert(0, str(HARNESS))
import host_adapter  # noqa: E402
from results import compare_reports, failed_results, native_coverage  # noqa: E402


def find_linx_cxx():
    candidates = []
    for env_key in ("LINX_HOST_CXX", "CXX"):
        value = os.environ.get(env_key)
        if value:
            candidates.append(value)
    candidates.extend(["g++-15", "g++-14", "g++", "clang++"])
    probe = (
        "#if __cplusplus < 202002L\n#error c++20\n#endif\n"
        "int main() { _Float16 a = _Float16(1.0f); __bf16 b = __bf16(1.0f); return int(float(a) + float(b)) - 2; }\n"
    )
    seen = set()
    for candidate in candidates:
        resolved = shutil.which(candidate) or candidate
        if resolved in seen:
            continue
        seen.add(resolved)
        for std_flag in ("-std=c++23", "-std=c++20"):
            try:
                proc = subprocess.run(
                    [resolved, std_flag, "-x", "c++", "-", "-fsyntax-only"],
                    input=probe,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            except (OSError, subprocess.TimeoutExpired):
                break
            if proc.returncode == 0:
                return resolved, std_flag
    return None, None


class ResultStatusTests(unittest.TestCase):
    def test_native_coverage_requires_nonempty_complete_baseline(self):
        case = {"id": "case"}
        other = {"id": "other"}
        records = [{"case": "case", "route": r, "status": "BUILD_FAIL"} for r in ("cpu", "upstream")]
        self.assertTrue(native_coverage([case], records)[1])
        records.append({"case": "other", "route": "upstream", "status": "RUN_OK_UNCHECKED"})
        self.assertTrue(native_coverage([case, other], records)[1])
        records.append({"case": "other", "route": "cpu", "status": "RUN_FAIL"})
        self.assertTrue(native_coverage([case, other], records)[1])
        records[-1]["status"] = "RUN_OK_UNCHECKED"
        self.assertEqual(native_coverage([case, other], records), (["other"], []))

    def test_native_coverage_checks_inputs_and_status(self):
        cases = [{"id": "case", "suite": "kernel/QLI"}]
        cpu = {"case": "case", "route": "cpu", "status": "RUN_OK_UNCHECKED"}
        native = {"case": "case", "route": "upstream", "status": "NUMERIC_PASS", "input_hashes": {"in": "a"}}
        self.assertTrue(native_coverage(cases, [cpu, native])[1])
        cpu.update(status="NUMERIC_PASS", input_hashes={"in": "b"})
        self.assertTrue(native_coverage(cases, [cpu, native])[1])
        cpu.update(input_hashes={"in": "a"})
        self.assertEqual(native_coverage(cases, [cpu, native]), (["case"], []))

    def test_union_preserves_the_strongest_native_check(self):
        def report(route, status, digest="a"):
            return {
                "provenance": {"benchmark_source_sha256": "same"},
                "cases": [{"id": "a"}],
                "records": [{"case": "a", "route": route, "status": status, "input_hashes": {"in": digest}}],
            }

        numeric = report("upstream", "NUMERIC_PASS")
        runs = [numeric, report("upstream", "RUN_OK_UNCHECKED"), report("upstream", "BUILD_FAIL")]
        cpu = report("cpu", "NUMERIC_PASS")
        self.assertEqual(compare_reports(cpu, runs), (["a"], []))
        self.assertTrue(compare_reports(report("cpu", "RUN_OK_UNCHECKED"), runs)[1])
        self.assertTrue(compare_reports(cpu, [*runs, report("upstream", "NUMERIC_PASS", "b")])[1])
        numeric["records"].clear()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            compare_reports(cpu, runs)
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            compare_reports(cpu, [{**numeric, "provenance": {"benchmark_source_sha256": "other"}}])
        with self.assertRaisesRegex(ValueError, "definition mismatch"):
            compare_reports(cpu, [{**numeric, "cases": [{"id": "a", "pes": 4}]}])

    def test_embedded_check_requires_numeric_pass(self):
        case = {"id": "case", "embedded": True}
        record = {"case": "case", "route": "cpu", "status": "RUN_OK_UNCHECKED"}
        self.assertTrue(failed_results([case], [record], ["cpu"]))
        record["status"] = "NUMERIC_PASS"
        self.assertFalse(failed_results([case], [record], ["cpu"]))

    def test_cpu_failures(self):
        for status in ("BUILD_FAIL", "BUILD_TIMEOUT", "COMPILER_CRASH", "RUN_FAIL", "RUN_TIMEOUT", "NUMERIC_FAIL"):
            with self.subTest(status=status):
                record = {"case": "case", "route": "cpu", "status": status}
                self.assertTrue(failed_results([{"id": "case"}], [record], ["cpu"]))
                other = {"case": "case", "route": "upstream", "status": "BUILD_FAIL"}
                self.assertTrue(failed_results([{"id": "case"}], [record, other], ["cpu", "upstream"]))

    def test_missing_and_unchecked_numeric(self):
        case = {"id": "case", "numeric": {"oracle": "reference"}}
        self.assertTrue(failed_results([case], [], ["cpu"]))
        record = {"case": "case", "route": "cpu", "status": "RUN_OK_UNCHECKED"}
        self.assertTrue(failed_results([case], [record], ["cpu"]))
        record["status"] = "NUMERIC_PASS"
        self.assertFalse(failed_results([case], [record], ["cpu"]))
        self.assertTrue(failed_results([case], [record], ["cpu", "upstream"]))

    def test_paired_upstream_failures(self):
        case = {"id": "case"}
        cpu = {"case": "case", "route": "cpu", "status": "RUN_OK_UNCHECKED"}
        native = {"case": "case", "route": "upstream", "status": "RUN_FAIL"}
        self.assertFalse(failed_results([case], [cpu, native], ["cpu", "upstream"]))
        self.assertTrue(failed_results([case], [native], ["upstream"]))
        native["status"] = "RUN_OK_UNCHECKED"
        self.assertFalse(failed_results([case], [native], ["upstream"]))


class HostAdapterTests(unittest.TestCase):
    def test_moe_dispatch_phases_use_host_barrier(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "test", Path(tmp) / "host" / "bench"
            source.mkdir()
            names = ("moe_dispatch_mt.hpp", "moe_dispatch_mt_dyn.hpp")
            for name in names:
                (source / name).write_text(
                    "static inline void mtBarrier(uint32_t phase)\n{\n"
                    "    while (sMtPhaseDone[0] < phase) {}\n}\nvoid run() { mtBarrier(6); }\n"
                )
            host_adapter.prepare(source, target)
            for name in names:
                migrated = (target / name).read_text()
                self.assertIn("bench_ptoc::synchronize()", migrated)
                self.assertNotIn("sMtPhaseDone", migrated)
                self.assertIn("mtBarrier(6)", migrated)

    def test_published_interfaces(self):
        src = "using V = Tile<Location::Vec, float, 16, 32, BLayout::RowMajor>; TLOAD<Shape, 8>(a, gm); TSHUF(x,y,z,0);"
        out = host_adapter.migrate(src)
        self.assertIn("32, pto::BankDistribution::Contiguous, BLayout::RowMajor", out)
        self.assertIn("TLOAD(a, gm)", out)
        self.assertIn("TSHUFFLE(x,y,z,0)", out)
        self.assertEqual(host_adapter.distribute(out), out)

    def test_shared_load_shape_and_weight_layout(self):
        code = "auto result = TLOAD<Shape,1>(iter(r, c)); TLOAD<OIHW2NK,8>(weights, gm, params);"
        out = host_adapter.migrate(code)
        self.assertIn("TLOAD<Shape>(iter(r, c))", out)
        self.assertIn("TLOAD<OIHW2NK>(weights, gm, params)", out)

    def test_nested_tile_aliases(self):
        code = "using A = SharedTile<SharedMatrixLeft<T, rows, width(1, 2), r, c>>; // Tile<X, T, R, C>"
        out = host_adapter.distribute(code)
        self.assertIn("width(1, 2), pto::BankDistribution::Contiguous, r, c", out)
        self.assertTrue(out.endswith("// Tile<X, T, R, C>"))

    def test_migrate_core_constructs(self):
        src = (
            "void kernel(float* ptr, int rows, int cols) {\n"
            "    __builtin_linx_sync_core();\n"
            "    global_tensor<float, RowMajor<DYNAMIC, DYNAMIC>> gm(ptr, rows, cols);\n"
            "    auto view = pto::TPARTVIEW<PartTile, 1, 2>(parent);\n"
            "    pto::TileArray<PartTile, 1, 2> out;\n"
            "    TCMP<CmpMode::LT>(mask, view[0][0], b);\n"
            "    TSEL(selected, mask, yes);\n"
            "    TADDS(out[0][1], selected, 2.0f);\n"
            "    auto done = TASSEMBLY<FullTile>(std::move(out));\n"
            "    TMATMUL_ACC(accOut, accIn, left, right);\n"
            "    auto alias = pto::reinterpret_tile<uint32_t>(buf);\n"
            "    TADDS(alias, alias, 1u);\n"
            "}\n"
        )
        out = host_adapter.migrate(src)
        self.assertIn("bench_ptoc::synchronize()", out)
        self.assertIn(
            "auto gm=bench_ptoc::memory<global_tensor<float, RowMajor<DYNAMIC, DYNAMIC>>>(ptr, rows, cols)", out
        )
        self.assertIn("auto view = pto::TileReader(parent);", out)
        self.assertIn("view.template read<PartTile>((0)*PartTile::LogicalTileBytes/128)", out)
        self.assertIn("pto::TileWriter<FullTile> out;", out)
        self.assertIn("bench_ptoc::compare<CmpMode::LT>(", out)
        self.assertIn("bench_ptoc::select(selected, mask, yes)", out)
        self.assertIn("TADDS(bench_ptoc::slot<PartTile,2>(out,1), selected, 2.0f)", out)
        self.assertIn("out.finish()", out)
        self.assertIn("auto previous=accIn; TMATMUL_ACC(accOut, previous, left, right);", out)
        self.assertIn("auto alias = bench_ptoc::bits_copy<uint32_t>(buf)", out)
        self.assertIn("pto::TMOV(buf,pto::reinterpret_tile<", out)

    def test_migrate_headers_storage_and_traits(self):
        src = (
            "#include <common/pto_tileop.hpp>\n"
            "#include <type_traits>\n"
            "void f(__bf16 x, __fp8_e4m3 y) {\n"
            "    auto bx = __BF16_STORAGE(x);\n"
            "    auto by = __F8E4M3_STORAGE(y);\n"
            "    constexpr auto tc = type_traits<float>::TypeCode;\n"
            "    using TT = tile_type_traits<MyTile>;\n"
            "    TIMG2COL_SPART<Shape>(dst, src, params, 4);\n"
            "}\n"
        )
        out = host_adapter.migrate(src)
        self.assertIn("#include <pto/pto-inst.hpp>", out)
        self.assertNotIn("<common/pto_tileop.hpp>", out)
        self.assertIn("#include <type_traits>", out)
        self.assertIn("bench_ptoc::storageBits(x)", out)
        self.assertIn("bench_ptoc::storageBits(y)", out)
        self.assertIn("pto::linx_cpu::type_traits<float>::TypeCode", out)
        self.assertIn("pto::linx_cpu::tile_type_traits<MyTile>", out)
        self.assertIn("TIMG2COL<Shape>(dst, src, params)", out)

    def test_prepare_records_unified_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = base / "src"
            dst = base / "host" / "bench"
            (src / "kernels/basic_op/gather/detail").mkdir(parents=True)
            (src / "kernels/basic_op/gather/detail/gather.hpp").write_text(
                "void f() { __builtin_linx_sync_core(); MGATHER(dst, table, rows); }\n"
            )
            host_adapter.prepare(src, dst)
            migrated = (dst / "kernels/basic_op/gather/detail/gather.hpp").read_text()
            patch_text = (base / "host/host-adapter.patch").read_text()
            self.assertIn("bench_ptoc::synchronize()", migrated)
            self.assertIn("bench_ptoc::gatherRows(dst, table, rows)", migrated)
            self.assertIn("--- a/kernels/basic_op/gather/detail/gather.hpp", patch_text)
            self.assertIn("+++ b/kernels/basic_op/gather/detail/gather.hpp", patch_text)


class BridgeCppTests(unittest.TestCase):
    def test_benchmark_adapter_cpp(self):
        pto_isa = Path(os.environ.get("PTO_ISA_ROOT", ROOT)).resolve()
        if not (pto_isa / "include/common/pto_tileop.hpp").is_file():
            self.skipTest(f"Linx CPU-SIM headers are not present under {pto_isa / 'include'}")
        compiler, std_flag = find_linx_cxx()
        if not compiler:
            self.skipTest("No C++20/23 compiler with _Float16 and __bf16 support found")
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "benchmark_adapter"
            cmd = [
                compiler,
                std_flag,
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-D__CPU_SIM",
                "-DPTO_CPU_SIM_TARGET_LINX",
                f"-I{pto_isa / 'include'}",
                str(HARNESS / "benchmark_adapter.cpp"),
                "-o",
                str(exe),
            ]
            build = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

            legacy_src = Path(tmp) / "legacy_include.cpp"
            legacy_exe = Path(tmp) / "legacy_include"
            legacy_src.write_text(
                "#include <common/pto_tileop.hpp>\n"
                "int main() {\n"
                "    pto::Tile<pto::Location::Vec, float, 1, 32, pto::BankDistribution::Contiguous> t;\n"
                "    pto::TEXPANDS(t, 4.0f);\n"
                "    return pto::linx_cpu::read(t, 0, 0) == 4.0f ? 0 : 1;\n"
                "}\n"
            )
            legacy_cmd = [
                compiler,
                std_flag,
                "-O2",
                "-pthread",
                "-D__CPU_SIM",
                "-DPTO_CPU_SIM_TARGET_LINX",
                f"-I{HARNESS / 'bridge'}",
                f"-I{pto_isa / 'include'}",
                str(legacy_src),
                "-o",
                str(legacy_exe),
            ]
            legacy_build = subprocess.run(legacy_cmd, capture_output=True, text=True, timeout=60)
            self.assertEqual(legacy_build.returncode, 0, legacy_build.stdout + legacy_build.stderr)
            legacy_run = subprocess.run([str(legacy_exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(legacy_run.returncode, 0, legacy_run.stdout + legacy_run.stderr)

    def test_runner_cli_validates_missing_pto_isa(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            bench = base / "bench"
            bench.mkdir()
            empty_pto = base / "empty_pto"
            empty_pto.mkdir()
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tests/cpu/test_linx_supernpubench.py"),
                    "--benchmark",
                    str(bench),
                    "--pto-isa",
                    str(empty_pto),
                    "--routes",
                    "cpu",
                    "--output-dir",
                    str(base / "out"),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Linx CPU-SIM headers not found", proc.stderr)


if __name__ == "__main__":
    unittest.main()
