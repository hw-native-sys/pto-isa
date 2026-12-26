#!/usr/bin/env python3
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

import importlib.util
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def norm_path(path):
    return os.path.normcase(os.path.abspath(str(path)))


def load_module(relative):
    """Load the complete production module, including its real dependencies."""
    name = "host_regression_" + relative.replace("/", "_").replace(".", "_")
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("relative", ["tests/run_cpu.py", "tests/run_costmodel.py", "tests/script/cpu_bfloat16.py"])
@pytest.mark.parametrize(
    "family,cc_name",
    [
        ("g++-14", "gcc-14"),
        ("clang++-18", "clang-18"),
        ("aarch64-linux-gnu-g++-14", "aarch64-linux-gnu-gcc-14"),
        ("g++", "gcc"),
        ("clang++", "clang"),
        ("aarch64-linux-gnu-g++", "aarch64-linux-gnu-gcc"),
        ("aarch64-linux-gnu-clang++-18", "aarch64-linux-gnu-clang-18"),
        ("g++-14.exe", "gcc-14.exe"),
        ("clang++-18.exe", "clang-18.exe"),
        ("aarch64-linux-gnu-g++-14.exe", "aarch64-linux-gnu-gcc-14.exe"),
    ],
)
def test_explicit_compiler_keeps_installation(tmp_path, monkeypatch, relative, family, cc_name):
    module = load_module(relative)
    derive = getattr(module, "derive_cc_from_cxx", None) or module._derive_cc_from_cxx
    exe = ".exe" if os.name == "nt" and not family.endswith(".exe") else ""
    file_family = family + exe
    file_cc_name = cc_name + exe
    selected = tmp_path / "selected"
    other = tmp_path / "other"
    selected.mkdir()
    other.mkdir()
    generic = (other / "gcc.exe", other / "clang.exe") if os.name == "nt" else (other / "gcc", other / "clang")
    for path in [selected / file_family, selected / file_cc_name, other / file_cc_name, *generic]:
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
    monkeypatch.setenv("PATH", str(other))
    assert norm_path(derive(str(selected / file_family))) == norm_path(selected / file_cc_name)
    (selected / file_cc_name).unlink()
    assert norm_path(derive(str(selected / file_family))) == norm_path(other / file_cc_name)


def test_unknown_compiler_does_not_guess():
    module = load_module("tests/run_cpu.py")
    assert module._derive_cc_from_cxx("/missing/unknown") is None


@pytest.mark.parametrize("name", ["c++", "c++.exe"])
def test_cxx_prefers_sibling_cc(tmp_path, monkeypatch, name):
    module = load_module("tests/run_cpu.py")
    cc_name = "cc.exe" if os.name == "nt" else "cc"
    selected = tmp_path / "selected"
    other = tmp_path / "other"
    selected.mkdir()
    other.mkdir()
    sibling = selected / cc_name
    fallback = other / cc_name
    for path in (sibling, fallback):
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
    monkeypatch.setenv("PATH", str(other))
    target = str(selected / name)
    assert norm_path(module._derive_cc_from_cxx(target)) == norm_path(sibling)
    sibling.unlink()
    assert norm_path(module._derive_cc_from_cxx(target)) == norm_path(fallback)


def test_bare_command_name_uses_path_installation(tmp_path, monkeypatch):
    module = load_module("tests/run_cpu.py")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = ".exe" if os.name == "nt" else ""
    cxx = bin_dir / ("g++-14" + exe)
    cc = bin_dir / ("gcc-14" + exe)
    for path in (cxx, cc):
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    assert norm_path(module._derive_cc_from_cxx("g++-14")) == norm_path(cc)


def test_cxx_without_cc_returns_none(tmp_path, monkeypatch):
    module = load_module("tests/run_cpu.py")
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert module._derive_cc_from_cxx(str(tmp_path / "c++")) is None
