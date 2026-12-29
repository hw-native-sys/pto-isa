#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build and execute the one-level-arch or microbenchmark manifest on the selected backends.

Both routes use the benchmark's own main, inputs, golden outputs and tolerances.
The host source migration, tool invocations and numerical results are recorded.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).with_name("linx_supernpubench")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
sys.path.insert(0, str(FIXTURES))
from host_adapter import prepare as prepare_host  # noqa: E402
from results import failed_results, native_coverage  # noqa: E402


def execute(argv, cwd, log, timeout):
    start = time.monotonic()
    with log.open("wb") as stream:
        proc = subprocess.Popen(
            list(map(str, argv)), cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        timed = False
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed = True
            os.killpg(proc.pid, signal.SIGKILL)
            code = proc.wait()
    return dict(
        argv=list(map(str, argv)),
        cwd=str(cwd),
        log=str(log),
        returncode=code,
        timeout=timed,
        seconds=round(time.monotonic() - start, 3),
    )


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def provenance(args, bench, pto_isa):
    def revision(path):
        if not path:
            return None
        proc = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
        return proc.stdout.strip() if proc.returncode == 0 else None

    def digest(root, suffixes):
        result = hashlib.sha256()
        for path in sorted(root.rglob("*")):
            if path.is_file() and (path.suffix in suffixes or path.name == "Makefile"):
                result.update(str(path.relative_to(root)).encode() + b"\0")
                result.update(path.read_bytes())
        return result.hexdigest()

    return dict(
        benchmark_revision=revision(args.benchmark),
        benchmark_source_sha256=digest(bench, {".cpp", ".hpp", ".h", ".c", ".py", ".mk", ".s"}),
        backend_revision=revision(pto_isa) if pto_isa else None,
        backend_headers_sha256=digest(pto_isa / "include", {".hpp", ".h"})
        if pto_isa and (pto_isa / "include").is_dir()
        else None,
        adapter_sha256=digest(FIXTURES, {".cpp", ".hpp", ".h", ".py", ".s", ".json"}),
        upstream_revision=revision(args.upstream),
        model_revision=revision(args.model),
        native_compiler_sha256=hashlib.sha256((args.toolchain / "bin/clang").read_bytes()).hexdigest()
        if args.toolchain
        else None,
        model_binary_sha256=hashlib.sha256((args.model / "bin/gfrun").read_bytes()).hexdigest() if args.model else None,
        compiler=args.compiler,
        toolchain=str(args.toolchain) if args.toolchain else None,
        sanitized=args.sanitize,
        device_abi="musl-worker" if args.worker_entry else "hosted",
        worker_entry_sha256=hashlib.sha256(args.worker_entry.read_bytes()).hexdigest() if args.worker_entry else None,
    )


def detect_cxx_std_flag(compiler):
    probe = "int main() { return 0; }\n"
    for flag in ("-std=c++23", "-std=c++20"):
        proc = subprocess.run(
            [compiler, flag, "-x", "c++", "-", "-fsyntax-only"], input=probe, capture_output=True, text=True
        )
        if proc.returncode == 0:
            return flag
    return "-std=c++20"


def micro_cases(root):
    """Use the upstream inventory, including hand-maintained FIXP modes."""
    cases = []
    for item in json.loads((root / "coverage.json").read_text())["active"]:
        name = item["name"]
        mode = item.get("mode", "")
        family = item["family"]
        cooperative = "shared" in mode or mode.startswith("trans_") or item["operation"] == "TIMG2COL"
        settings = ["FIXP_MODE=" + mode.upper()] if family == "fixp" else ["TESTCASE=" + name]
        checked = item["operation"] not in {"GMOV", "TPREFETCH"}
        cases.append(dict(id=name, suite=family, args=settings, pes=4 if cooperative else 1, embedded=checked))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True, help="SuperNPUBench checkout")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--pto-isa",
        type=Path,
        default=Path(os.environ["PTO_ISA_ROOT"]) if "PTO_ISA_ROOT" in os.environ else ROOT,
        help="pto-isa checkout providing Linx CPU-SIM headers (defaults to PTO_ISA_ROOT or repository root)",
    )
    parser.add_argument("--suite", choices=("one-level", "micro", "qli"), default="one-level")
    parser.add_argument("--compiler", default="g++")
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--toolchain", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--worker-entry",
        type=Path,
        help="Use the standalone gfrun worker ABI; supply its matching bare program entry assembly",
    )

    parser.add_argument("--musl-libs", type=Path)
    parser.add_argument("--routes", default="cpu,upstream")
    parser.add_argument(
        "--require-native-passes",
        action="store_true",
        help="Require coverage of every passing gfrun case in a paired run, including identical numeric inputs",
    )
    parser.add_argument(
        "--input-dir", type=Path, action="append", default=[], help="Reuse input and golden files from a previous run"
    )
    parser.add_argument("--ids", default="")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--sanitize", action="store_true")
    args = parser.parse_args()
    for name in ("benchmark", "pto_isa", "upstream", "toolchain", "model", "musl_libs", "worker_entry"):
        if getattr(args, name):
            setattr(args, name, getattr(args, name).resolve())
    routes = args.routes.split(",")
    if any(r not in ("cpu", "upstream") for r in routes) or len(set(routes)) != len(routes):
        parser.error("routes must be cpu and/or upstream")
    if "cpu" in routes and not all(
        (args.pto_isa / "include/pto/cpu/linx" / header).is_file() for header in ("pto_instr.hpp", "block_runtime.hpp")
    ):
        parser.error(
            f"Linx CPU-SIM headers not found under {args.pto_isa / 'include'}; supply --pto-isa or set PTO_ISA_ROOT to a checkout with runSmt0 and runBlock"
        )
    if args.require_native_passes and set(routes) != {"cpu", "upstream"}:
        parser.error("--require-native-passes requires both cpu and upstream routes")
    if "upstream" in routes and not all((args.upstream or args.suite == "qli", args.toolchain, args.model)):
        parser.error("upstream requires --toolchain, --model and (except for standalone QLI) --upstream")
    if args.jobs < 1 or args.timeout < 1:
        parser.error("jobs and timeout must be positive")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    stack_soft, stack_hard = resource.getrlimit(resource.RLIMIT_STACK)
    min_stack = 512 << 20
    if stack_soft != resource.RLIM_INFINITY and stack_soft < min_stack:
        target_stack = min_stack if stack_hard == resource.RLIM_INFINITY else min(min_stack, stack_hard)
        resource.setrlimit(resource.RLIMIT_STACK, (target_stack, stack_hard))
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("use a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    pto_isa = args.pto_isa
    std_flag = detect_cxx_std_flag(args.compiler)
    micro = args.suite == "micro"
    subtree = "microbenchmark" if micro else "benchmark/one-level-arch"
    bench = args.benchmark / subtree
    source_info = provenance(args, bench, pto_isa)
    (output / "provenance.json").write_text(json.dumps(source_info, indent=2) + "\n")
    cases = micro_cases(bench) if micro else json.loads((FIXTURES / "cases.json").read_text())
    if args.suite == "qli":
        cases = [
            dict(id=f"QLI-T{tokens}-K{k}", suite="kernel/QLI", args=[], pes=4, tokens=tokens, k=k)
            for tokens, k in ((128, 8), (257, 17), (640, 512))
        ]
        qli = bench / "test/kernel/QLI"
        reference = module(qli / "reference.py", "reference")
    if args.ids:
        ids = set(args.ids.split(","))
        if ids - {c["id"] for c in cases}:
            parser.error("unknown case ID")
        cases = [c for c in cases if c["id"] in ids]
    os.environ["LINX_HOST_CXX"] = shutil.which(args.compiler) or args.compiler
    host = output / "host/SuperNPUBench" / subtree
    if "cpu" in routes:
        prepare_host(bench, host)
        if micro:
            common = Path("benchmark/one-level-arch/test/common")
            shutil.copytree(args.benchmark / common, host.parent / common)
    if "cpu" in routes and args.suite == "one-level":
        guard = bench / "test/solution/tileop-test/common/guard_io.c"
        record = execute(
            [args.compiler, "-x", "c", "-c", guard, "-o", output / "guard_io.o"], output, output / "guard-io.log", 60
        )
        if record["returncode"]:
            raise RuntimeError(f"guard_io compile failed: {record['log']}")
    opt = "-O1 -g1 -fsanitize=address,undefined -fno-omit-frame-pointer" if args.sanitize else "-O2"

    def launch_mode(case):
        if case["pes"] == 1:
            return "smt0"
        suite = case["suite"]
        if (
            suite in ("kernel/QLI", "fixp")
            or "TESTCASE=fa_2d_unroll_gmma" in case["args"]
            or "TESTCASE=fa_fixpipe" in case["args"]
            or "TESTCASE=fa_gmma_kchains" in case["args"]
            or "TESTCASE=fa_lowp_algC_final" in case["args"]
            or "TESTCASE=fa_lowp_algD" in case["args"]
            or "TESTCASE=fa_lowp_algD2" in case["args"]
        ):
            return "lxt1-4"
        if suite == "kernel/matmul" and (
            "TESTCASE=matmul_shared" in case["args"]
            or "TESTCASE=matmul_hif4_l1_quantize" in case["args"]
            or ("TESTCASE=matmul_lowp" in case["args"] and "LOWP_REUSE_A=on" not in case["args"])
        ):
            return "lxt1-4"
        if suite in {
            "memory",
            "solution/group_token_old",
            "solution/group_token_vec",
            "solution/mega_moe",
            "solution/normalization/group_norm_grad",
            "solution/transpose",
        }:
            return "block"
        if suite == "solution/quant/dynamic_mx_quant" and any(a.startswith("TYPE=TAIL_") for a in case["args"]):
            return "block"
        if suite.startswith("kernel/") and suite not in {"kernel/matmul", "kernel/fa", "kernel/QLI", "kernel/conv2d"}:
            return "block"
        return "core4"

    def launcher(case):
        mode = launch_mode(case)
        dump = case.get("numeric", {}).get("memory_dump_bytes", 0)
        return output / f"launcher_{mode}_{dump}.o"

    if "cpu" in routes:
        for case in cases:
            obj = launcher(case)
            if obj.exists():
                continue
            dump = case.get("numeric", {}).get("memory_dump_bytes", 0)
            mask = {"block": 15, "lxt1-4": 30}.get(launch_mode(case), 0)
            cmd = [
                args.compiler,
                f"-I{pto_isa}/include",
                "-D__CPU_SIM",
                "-DPTO_CPU_SIM_TARGET_LINX",
                std_flag,
                *opt.split(),
                "-pthread",
                "-ffp-contract=off",
                f"-DPES={case['pes']}",
                f"-DLINX_BENCH_DUMP_BYTES={dump}",
                f"-DLINX_BENCH_MASK={mask}",
                "-c",
                FIXTURES / "launcher.cpp",
                "-o",
                obj,
            ]
            rec = execute(cmd, output, obj.with_suffix(".log"), args.timeout)
            if rec["returncode"]:
                raise RuntimeError(f"launcher compile failed: {rec['log']}")
    startup_objects = []
    if "upstream" in routes and args.suite != "qli":
        # Some benchmark suites define their own link recipe. Supply the same
        # upstream hosted entry and worker to every native executable.
        common = args.benchmark / "benchmark/one-level-arch/test/common"
        sources = (
            common / "ssm_runtime/adapter.c",
            common / "ssm_runtime/group_worker.c",
            common / "ssm_main_bridge.s",
        )
        if args.worker_entry:
            sources = (common / "src/group_worker_runtime.c",)
        for src in sources:
            obj = output / (src.stem + ".o")
            rec = execute(
                [
                    args.toolchain / "bin/clang",
                    "-mlxbc",
                    "-D__linx",
                    "-O2",
                    "-ffreestanding",
                    "-fno-builtin",
                    "-c",
                    src,
                    "-o",
                    obj,
                ],
                output,
                output / (src.stem + ".log"),
                60,
            )
            if rec["returncode"]:
                raise RuntimeError(f"could not compile the benchmark hosted runtime: {rec['log']}")
            startup_objects.append(str(obj))
    # Generate each input/golden set once, then copy it identically to both routes.
    benchmark_oracles = None
    if any(case.get("numeric") for case in cases):
        import benchmark_oracles as _benchmark_oracles
        import numpy as np

        benchmark_oracles = _benchmark_oracles
        base_oracle = module(bench / "test/kernel/res_check_all.py", "bench_oracle")
        matmul = module(bench / "test/kernel/matmul/src/gfrun_matmul.py", "matmul_oracle")
        if matmul._HAS_TORCH:
            matmul.torch.set_num_threads(1)
    for case in cases:
        if not case.get("numeric"):
            continue
        folder = output / "inputs" / case["id"]
        folder.mkdir(parents=True, exist_ok=True)
        n = case["numeric"]
        if args.input_dir:
            source = next((base / case["id"] for base in args.input_dir if (base / case["id"]).is_dir()), None)
            if source is None:
                raise FileNotFoundError(f"missing frozen inputs for {case['id']}")
            shutil.copytree(source, folder, dirs_exist_ok=True)
            continue
        if "checker" in n:
            record = execute(
                [sys.executable, bench / n["checker"], "gen", n["name"], folder], output, folder / "prepare.log", 60
            )
            if record["returncode"]:
                raise RuntimeError(f"{case['id']} input generation failed")
        elif n.get("oracle") and n["oracle"] != "torch.matmul":
            golden = benchmark_oracles.prepare(bench, case, folder, module)
            if golden is not None:
                np.save(folder / "golden.npy", np.asarray(golden).reshape(-1))
        elif case["id"].startswith("N"):
            oracle_name = "matmul_reuseB" if case["id"] == "N0009" else case["name"]
            ref = next(c for c in base_oracle.CASES if c.name == oracle_name)
            np.save(folder / "golden.npy", np.asarray(ref.prepare(folder), dtype=ref.output_dtype).reshape(-1))
        else:
            matmul.gen_input_and_golden(case["name"], str(folder), SimpleNamespace(seed=n["seed"]))
            np.save(folder / "golden.npy", np.fromfile(folder / "golden.bin", dtype="f4"))
        (folder / n.get("output_name", "out.bin")).unlink(missing_ok=True)

    def save_result(folder, record, status):
        record["status"] = status
        (folder / "result.json").write_text(json.dumps(record, indent=2) + "\n")
        print(record["case"], record["route"], status, flush=True)
        return record

    def run(case, route):
        folder = output / "results" / case["id"] / route
        folder.mkdir(parents=True, exist_ok=True)
        numeric = case.get("numeric")
        dump_bytes = numeric.get("memory_dump_bytes", 0) if numeric else 0
        file_io = numeric and not dump_bytes
        data = folder / "data"
        if numeric:
            if numeric.get("oracle") == "fa_algd":
                config = dict(a.split("=", 1) for a in case["args"])
                data = data / f"fa_lowp_algD_Sq{config['Sq']}_Skv{config['Skv']}"
            shutil.copytree(output / "inputs" / case["id"], data, dirs_exist_ok=True)
            (data / numeric.get("output_name", "out.bin")).unlink(missing_ok=True)
        settings = [a for a in case["args"] if not a.startswith("res_check=")]
        argv = ["make", "-B", "-j1", *settings, f"OBJ_ROOT={folder}/output", "all"]
        extra_objects = ""
        if dump_bytes:
            asm = folder / "embedded.s"
            asm.write_text(benchmark_oracles.embedded_assembly(bench, case, data))
            extra_objects = str(asm)
        if route == "cpu":
            flags = f"-include {FIXTURES}/bridge/benchmark_ptoc.hpp -I{FIXTURES}/bridge -I{pto_isa}/include -ffp-contract=off -D__CPU_SIM -DPTO_CPU_SIM_TARGET_LINX -pthread"
            cflags = " ".join(a.partition("=")[2] for a in settings if a.startswith("CFLAGS="))
            argv += [
                "PLAT=cpu",
                f"CXX={FIXTURES}/cxx.py",
                f"CC={args.compiler}",
                f"AS={args.compiler}",
                f"LINK={args.compiler}",
                f"CXX_VER={std_flag}",
                f"CC_O=-c {opt} {cflags}",
                f"CC_OPTS={flags}",
                f"CC_LINK={opt} -pthread {launcher(case)}",
            ]
        elif args.suite != "qli":
            flags = f"-I{args.upstream}/include -ffp-contract=off -isystem {args.toolchain}/lib/clang/15.0.4/include/tileop-api"
            link = "-static -nostartfiles -nostdlib++ " + " ".join(startup_objects)
            if args.worker_entry:
                link = "-static -nostdlib++ " + (
                    " ".join(startup_objects) if file_io else f"-nostartfiles {args.worker_entry}"
                )
            if args.musl_libs:
                link += f" -L{args.musl_libs}"
            argv += ["PLAT=linx", f"COMPILER_DIR={args.toolchain}/bin", f"CC_OPTS={flags}", f"CC_LINK={link}"]
        argv.append(f"EXTRA_OBJ_FILES={extra_objects}")
        data_path = data if route == "cpu" or args.worker_entry else "."
        if micro:
            argv.append("res_check=on")
        else:
            argv += ["res_check=on", f"CHK_DIR={data_path}"] if file_io else ["res_check=off"]
        if case["suite"].startswith("solution/tileop-test/"):
            defines = "-D__linx -DENABLE_TENSOR_INSTR" if route == "upstream" else "-D__cpu_sim__"
            if numeric:
                defines += f' -DRES_CHECK -DCHK_DIR=\\"{data_path}\\"'
            argv += [f"DEFINES={defines}"]
            if route == "cpu":
                argv += [f"GUARD_IO_OBJ={output}/guard_io.o", f"--old-file={output}/guard_io.o"]
        record = dict(
            case=case["id"],
            route=route,
            pes=case["pes"],
            input_hashes={},
            numeric=bool(numeric or case.get("embedded") or args.suite == "qli"),
        )
        if route == "cpu":
            record["launch"] = launch_mode(case)
        if args.suite == "qli":
            tokens, k = case["tokens"], case["k"]
            seed = 41022 if tokens == 640 else 41021
            fixture = reference.fixture(tokens, seed)
            record["seed"] = seed
            if route == "upstream":
                cmd = [
                    sys.executable,
                    qli / "run.py",
                    "--compiler-dir",
                    args.toolchain / "bin",
                    "--gfrun",
                    args.model / "bin/gfrun",
                    "--tokens",
                    str(tokens),
                    "--k",
                    str(k),
                    "--seed",
                    str(seed),
                    "--out",
                    data,
                ]
                record["run"] = execute(cmd, folder, folder / "run.log", args.timeout)
                if record["run"]["returncode"]:
                    return save_result(folder, record, "RUN_TIMEOUT" if record["run"]["timeout"] else "RUN_FAIL")
                for name in fixture:
                    path = data / (name + ".bin")
                    record["input_hashes"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
                return save_result(folder, record, "NUMERIC_PASS")
            for name, array in fixture.items():
                path = folder / (name + ".bin")
                array.astype(array.dtype.newbyteorder("<")).tofile(path)
                record["input_hashes"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            # QLI has a standalone native startup, so use the standard
            # CPU rules with a dedicated C++ translation unit and flags.
            argv = [
                args.compiler,
                *flags.split(),
                std_flag,
                *opt.split(),
                "-fno-strict-aliasing",
                f"-I{host}/kernels",
                f"-DQLI_TOKENS={tokens}",
                f"-DQLI_K={k}",
                "-Dmain=supernpubench_main",
                "src/qli.cpp",
                launcher(case),
                "-o",
                folder / "output/qli.elf",
            ]
            (folder / "output").mkdir()
        if numeric:
            record["input_hashes"] = {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(data.iterdir())
                if p.suffix in (".bin", ".npy")
            }
            # These fixtures generate all values in the kernel. Their reference
            # is the named entry in golden.py and there are no binary inputs.
            if not record["input_hashes"] and numeric.get("name") in {
                "tci",
                "tci_desc",
                "tci_s16",
                "tci_u16",
                "tci_u32",
                "tgpr2t",
                "ttri",
            }:
                reference_key = f"{numeric['checker']}#{numeric['name']}"
                record["input_hashes"][reference_key] = hashlib.sha256(
                    (bench / numeric["checker"]).read_bytes()
                ).hexdigest()
        record["build"] = execute(
            argv,
            (host if route == "cpu" else bench) / ("" if micro else "test") / case["suite"],
            folder / "build.log",
            args.timeout,
        )
        log = (folder / "build.log").read_text(errors="replace")
        if record["build"]["returncode"]:
            status = (
                "BUILD_TIMEOUT"
                if record["build"]["timeout"]
                else "COMPILER_CRASH"
                if any(s in log for s in ("PLEASE submit a bug report", "Stack dump:", "internal compiler error"))
                else "BUILD_FAIL"
            )
        else:
            (elf,) = (folder / "output").rglob("*.elf")
            record["elf"] = str(elf)
            argv = (
                [elf]
                if route == "cpu"
                else [
                    args.model / "bin/gfrun",
                    "-f",
                    elf,
                    "-s",
                    f"softcore.multiThreadNum={case['pes'] if args.worker_entry else 4}",
                    *(["--hosted-file-root", folder / "data"] if file_io and not args.worker_entry else []),
                    *(["--dump-memory", f"0x4000802000:{dump_bytes}:{data / 'dump.bin'}"] if dump_bytes else []),
                ]
            )
            host_cwd = folder / "data" if numeric and numeric.get("oracle") == "fa_algd" else folder
            cwd = host_cwd if route == "cpu" else args.model
            if route == "upstream" and args.worker_entry and numeric and numeric.get("oracle") == "fa_algd":
                cwd = host_cwd
                for item in ("configs", "lib"):
                    (cwd / item).symlink_to(args.model / item, target_is_directory=True)
            record["run"] = execute(argv, cwd, folder / "run.log", args.timeout)
            log = (folder / "run.log").read_text(errors="replace")
            bad = re.search(r"\b(ERROR|FATAL|ASSERT|CPU_EXCEPTION)\b", log)
            termination = (
                r"Reach the End of Benchmark! R2\s*=\s*0\b"
                if args.worker_entry
                else r"formal_End=1\s+formal_Abort=0\s+status=0\b"
            )
            ended = route == "cpu" or bool(re.search(termination, log))
            status = (
                "RUN_TIMEOUT"
                if record["run"]["timeout"]
                else "RUN_FAIL"
                if record["run"]["returncode"] or bad or not ended
                else "RUN_OK_UNCHECKED"
            )
            if case.get("embedded") and status == "RUN_OK_UNCHECKED":
                status = "NUMERIC_PASS"
            if args.suite == "qli" and status == "RUN_OK_UNCHECKED":
                try:
                    record["compare"] = reference.verify(folder, fixture, tokens, k)
                    status = "NUMERIC_PASS"
                except (AssertionError, OSError, ValueError) as error:
                    record["compare"] = str(error)
                    status = "NUMERIC_FAIL"
            if numeric and status == "RUN_OK_UNCHECKED":
                if "checker" in numeric:
                    record["check"] = execute(
                        [sys.executable, bench / numeric["checker"], "check", numeric["name"], folder / "data"],
                        folder,
                        folder / "check.log",
                        60,
                    )
                    status = "NUMERIC_PASS" if record["check"]["returncode"] == 0 else "NUMERIC_FAIL"
                else:
                    status, record["compare"] = benchmark_oracles.check(case, data)
        return save_result(folder, record, status)

    records = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        # Start the 8192-row matmul early so it overlaps the smaller builds.
        scheduled = sorted(cases, key=lambda case: "M=8192" not in case["args"])
        futures = [pool.submit(run, case, route) for case in scheduled for route in routes]
        for future in as_completed(futures):
            records.append(future.result())
    counts = {r: dict(Counter(x["status"] for x in records if x["route"] == r)) for r in routes}
    summary = dict(cases=cases, records=records, counts=counts, provenance=source_info)
    if args.require_native_passes:
        required, failures = native_coverage(cases, records)
        summary["coverage"] = dict(required=required, failures=failures)
        print(f"Native passes requiring CPU coverage: {len(required)}")
    else:
        failures = failed_results(cases, records, routes)
    (output / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(counts, indent=2))
    if failures:
        print("Failed or incomplete configurations:", ", ".join(failures))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
