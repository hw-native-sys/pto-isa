# --------------------------------------------------------------------------------
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------


"""Check the host runner's result with real directories and small executables."""
import argparse
import importlib.util
import os
from pathlib import Path

import pytest


@pytest.fixture
def runner(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "script"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("pto_all_cpu_results", scripts / "all_cpu_tests.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("layout", ["missing", "empty", "directories-only", "custom-root"])
def test_run_binaries_fails_without_executed_tests(runner, tmp_path, capsys, layout):
    args = argparse.Namespace(build_folder="custom build" if layout == "custom-root" else None, timeout=2, verbose=False)
    if layout != "missing":
        for _, build_rel in runner.TEST_SOURCES:
            bin_dir = runner.resolve_build_dir(tmp_path, build_rel, args) / "bin"
            bin_dir.mkdir(parents=True)
            if layout == "directories-only":
                (bin_dir / "not-a-binary").mkdir()

    code = runner.run_binaries(tmp_path, args)

    assert code == 1
    assert "TOTAL:0" in capsys.readouterr().out


@pytest.mark.skipif(os.name == "nt", reason="The real executable fixture uses the host POSIX shell")
@pytest.mark.parametrize("exit_code, expected", [(0, 0), (7, 1)], ids=["passed-binary", "failed-binary"])
def test_run_binaries_preserves_real_executable_result(runner, tmp_path, capsys, exit_code, expected):
    args = argparse.Namespace(build_folder=None, timeout=2, verbose=False)
    bin_dir = runner.resolve_build_dir(tmp_path, runner.TEST_SOURCES[0][1], args) / "bin"
    bin_dir.mkdir(parents=True)
    binary = bin_dir / "host-case"
    binary.write_text(f"#!/bin/sh\nexit {exit_code}\n", encoding="utf-8")
    binary.chmod(0o700)

    code = runner.run_binaries(tmp_path, args)

    assert code == expected
    assert "TOTAL:1" in capsys.readouterr().out
