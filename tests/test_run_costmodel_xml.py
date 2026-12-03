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

"""Exercise costmodel XML selection at the subprocess boundary."""

import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


def load_runner():
    spec = importlib.util.spec_from_file_location("costmodel_xml_runner", Path(__file__).with_name("run_costmodel.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CostmodelXmlTests(unittest.TestCase):
    def setUp(self):
        self.runner = load_runner()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.build = Path(self.temp.name) / "build with spaces"
        self.bin_dir = self.build / "bin"
        self.bin_dir.mkdir(parents=True)
        self.extension = ".exe" if os.name == "nt" else ""
        for name in ("tadd", "tmul"):
            (self.bin_dir / (name + self.extension)).touch()

    def execute(self, xml_dir=None, testcase="tadd", gtest_filter=None):
        args = argparse.Namespace(
            build_type="Release", testcase=testcase, xml_dir=xml_dir, gtest_filter=gtest_filter, verbose=False
        )
        with patch.object(self.runner, "run_command", return_value=0.0) as command:
            result = self.runner.execute_tests(args, Path(self.temp.name), self.build)
        self.assertEqual(result, 0)
        return command.call_args_list

    def test_relative_xml_dir_is_relative_to_build(self):
        calls = self.execute(xml_dir="reports with spaces/nested")
        report = self.build / "reports with spaces/nested/tadd.xml"
        self.assertIn(f"--gtest_output=xml:{report}", calls[0].args[0])
        self.assertTrue(report.parent.is_dir())

    def test_absolute_xml_dir_is_preserved(self):
        directory = Path(self.temp.name) / "outside build/reports"
        calls = self.execute(xml_dir=str(directory))
        self.assertIn(f"--gtest_output=xml:{directory / 'tadd.xml'}", calls[0].args[0])
        self.assertTrue(directory.is_dir())

    def test_all_selected_binaries_have_distinct_reports(self):
        calls = self.execute(xml_dir="reports", testcase=None)
        self.assertEqual(len(calls), 2)
        reports = [self.build / "reports" / f"{name}.xml" for name in ("tadd", "tmul")]
        for call, report in zip(calls, reports):
            self.assertIn(f"--gtest_output=xml:{report}", call.args[0])

    def test_single_selection_writes_only_selected_target(self):
        calls = self.execute(xml_dir="reports", testcase="tmul")
        self.assertEqual(len(calls), 1)
        self.assertEqual(Path(calls[0].args[0][0]).stem, "tmul")
        self.assertIn(f"--gtest_output=xml:{self.build / 'reports/tmul.xml'}", calls[0].args[0])

    def test_omitted_xml_flag_preserves_command(self):
        calls = self.execute()
        self.assertEqual(calls[0].args[0], [str(self.bin_dir / ("tadd" + self.extension))])
        self.assertEqual(calls[0].kwargs["cwd"], self.bin_dir)
        self.assertFalse((self.build / "reports").exists())

    def test_filter_remains_one_argument(self):
        calls = self.execute(gtest_filter="Suite.first:Suite.second")
        self.assertEqual(calls[0].args[0][1:], ["--gtest_filter=Suite.first:Suite.second"])

    def test_xml_dir_is_accepted_by_public_parser(self):
        with patch.object(sys, "argv", ["run_costmodel.py", "--xml-dir", "reports", "--no-build"]):
            args = self.runner.parse_arguments()
        self.assertEqual(args.xml_dir, "reports")
        self.assertTrue(args.no_build)

    def test_test_failure_is_propagated(self):
        args = argparse.Namespace(build_type="Release", testcase="tadd", xml_dir=None, gtest_filter=None, verbose=False)
        failure = subprocess.CalledProcessError(1, ["tadd"])
        with patch.object(self.runner, "run_command", side_effect=failure):
            with self.assertRaises(subprocess.CalledProcessError):
                self.runner.execute_tests(args, Path(self.temp.name), self.build)


if __name__ == "__main__":
    unittest.main()
