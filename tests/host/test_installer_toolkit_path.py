#!/usr/bin/env python3
# --------------------------------------------------------------------------------
# Copyright (c) 2026 gcw_Z57idahf
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

"""Run the complete setup CLI with controlled external installers, without CANN."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ToolkitInstallPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bash = shutil.which("bash")
        if cls.bash is None:
            raise unittest.SkipTest("Bash is required for the installation CLI")

    @staticmethod
    def write_executable(path, source):
        path.write_bytes(("#!/bin/bash\n" + source).encode("utf-8"))
        path.chmod(0o755)

    def run_installer(self, already_installed, space_in_path=False, pto_status=0):
        with tempfile.TemporaryDirectory(prefix="pto-install-path-") as directory:
            root = Path(directory)
            scripts = root / "scripts"
            scripts.mkdir()
            source = Path(__file__).resolve().parents[2] / "scripts/install_pto.sh"
            (scripts / "install_pto.sh").write_bytes(source.read_text(encoding="utf-8").encode("utf-8"))
            tools = root / "tools"
            tools.mkdir()
            toolkit = root / ("CANN toolkit" if space_in_path else "toolkit")
            if already_installed:
                setenv = toolkit / "cann/bin/setenv.bash"
                setenv.parent.mkdir(parents=True)
                setenv.write_text("# Existing CANN installation\n", encoding="utf-8")

            package = root / "pto-package.run"
            self.write_executable(package, 'printf "%s\\n" "$@" > "$PTO_TEST_INSTALL_ARGS"\nexit "$PTO_TEST_STATUS"\n')
            toolkit_package = root / "toolkit-package.run"
            self.write_executable(toolkit_package, "exit 0\n")
            self.write_executable(
                tools / "wget",
                'while [ "$#" -gt 0 ]; do\n'
                '  if [ "$1" = "-O" ]; then output="$2"; shift 2; else shift; fi\n'
                'done\ncp "$PTO_TEST_PACKAGE_SOURCE" "$output"\n',
            )
            # The CLI invokes GoogleTest's external clone/build/install after PTO.
            # Keep those operations in the fixture and never alter user Git config.
            self.write_executable(tools / "git", 'if [ "$1" = "clone" ]; then mkdir googletest; fi\nexit 0\n')
            for name in ("cmake", "make", "sudo"):
                self.write_executable(tools / name, "exit 0\n")

            env = {
                key: value
                for key, value in os.environ.items()
                if key.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP"}
            }
            env.update(
                PTO_TEST_PACKAGE_SOURCE=package.as_posix(),
                PTO_TEST_INSTALL_ARGS=(root / "pto-args.txt").as_posix(),
                PTO_TEST_STATUS=str(pto_status),
            )
            posix_root = subprocess.run(
                [self.bash, "-c", "pwd"], cwd=root, env=env, capture_output=True, text=True, check=True
            ).stdout.strip()
            command = [
                self.bash,
                "-c",
                'export PATH="$1/tools:$PATH"; shift; bash scripts/install_pto.sh "$@"',
                "fixture",
                posix_root,
                toolkit.as_posix(),
            ]
            if not already_installed:
                command.append(toolkit_package.as_posix())
            result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=30)
            target = root / "pto-args.txt"
            installer_args = target.read_text(encoding="utf-8").splitlines() if target.is_file() else []
            return result, installer_args, toolkit.as_posix()

    def assert_install_path(self, already_installed, space_in_path):
        result, installer_args, expected = self.run_installer(already_installed, space_in_path)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(installer_args, ["--full", "--quiet", "--install-path=" + expected])

    def test_existing_toolkit(self):
        self.assert_install_path(True, False)

    def test_existing_toolkit_with_spaces(self):
        self.assert_install_path(True, True)

    def test_toolkit_installed_by_cli(self):
        self.assert_install_path(False, False)

    def test_toolkit_installed_by_cli_with_spaces(self):
        self.assert_install_path(False, True)

    def test_existing_toolkit_pto_install_failure(self):
        result, _, _ = self.run_installer(True, pto_status=7)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("install PTO ISA package failed", result.stdout)

    def test_new_toolkit_pto_install_failure(self):
        result, _, _ = self.run_installer(False, pto_status=7)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("install PTO ISA package failed", result.stdout)


if __name__ == "__main__":
    unittest.main()
