# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the installer fetches GTest from the CANN third-party mirror without using Git."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


INSTALLER = Path(__file__).resolve().parents[2] / "scripts" / "install_pto.sh"
BASH = shutil.which("bash")

GTEST_URL = "https://cann-3rd.obs.cn-north-4.myhuaweicloud.com/googletest/googletest-1.14.0.tar.gz"
GTEST_SHA256 = "8ad598c73ad796e0d8280b082cebd82a630d73e73cd3c70057938a6501bba5d7"

# Stubs keep the test offline: curl never leaves the machine, and tar/cmake/make/sudo do nothing.
CURL_STUB = """#!/bin/sh
printf '%s\\n' "$*" >> "$TEST_CURL_LOG"
out=""
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    *) shift ;;
  esac
done
if [ -n "$out" ]; then : > "$out"; fi
printf '%s\\n' "$TEST_CURL_HTTP"
"""
SHA256SUM_STUB = """#!/bin/sh
printf '%s\\n' "$*" >> "$TEST_SHA_LOG"
cat >> "$TEST_SHA_IN_LOG"
exit "$TEST_SHA_RC"
"""
TAR_STUB = """#!/bin/sh
printf '%s\\n' "$*" >> "$TEST_TAR_LOG"
dir="."
while [ $# -gt 0 ]; do
  case "$1" in
    -C) dir="$2"; shift 2 ;;
    -xf) shift 2 ;;
    *) shift ;;
  esac
done
if [ "$TEST_TAR_RC" != "0" ]; then exit "$TEST_TAR_RC"; fi
mkdir -p "$dir/$TEST_TAR_LAYOUT"
"""
GENERIC_STUB = """#!/bin/sh
printf '%s\\n' "$*" >> "$TEST_@NAME@_LOG"
exit "$TEST_@NAME@_RC"
"""


@unittest.skipUnless(BASH, "Bash is required")
class TestInstallerGtestDownload(unittest.TestCase):
    def run_install_gtest(self, curl_http="200", sha_rc="0", tar_rc="0", tar_layout="googletest-1.14.0",
                          cmake_rc="0"):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            logs = {
                name: root / (name + ".log")
                for name in ("curl", "sha", "sha_in", "tar", "cmake", "make", "sudo", "git")
            }

            env = os.environ.copy()
            env.update(
                HOME=str(root / "home"),
                USERPROFILE=str(root / "home"),
                XDG_CONFIG_HOME=str(root / "home" / ".config"),
                GIT_CONFIG_NOSYSTEM="1",
                TEST_CURL_LOG=logs["curl"].as_posix(),
                TEST_CURL_HTTP=curl_http,
                TEST_SHA_LOG=logs["sha"].as_posix(),
                TEST_SHA_IN_LOG=logs["sha_in"].as_posix(),
                TEST_SHA_RC=sha_rc,
                TEST_TAR_LOG=logs["tar"].as_posix(),
                TEST_TAR_RC=tar_rc,
                TEST_TAR_LAYOUT=tar_layout,
                TEST_CMAKE_LOG=logs["cmake"].as_posix(),
                TEST_CMAKE_RC=cmake_rc,
                TEST_MAKE_LOG=logs["make"].as_posix(),
                TEST_MAKE_RC="0",
                TEST_SUDO_LOG=logs["sudo"].as_posix(),
                TEST_SUDO_RC="0",
                TEST_GIT_LOG=logs["git"].as_posix(),
                PATH=str(bin_dir) + os.pathsep + env.get("PATH", ""),
            )
            (root / "home").mkdir()
            env.pop("GIT_CONFIG_COUNT", None)

            commands = {
                "curl": CURL_STUB,
                "sha256sum": SHA256SUM_STUB,
                "tar": TAR_STUB,
                "cmake": GENERIC_STUB.replace("@NAME@", "CMAKE"),
                "make": GENERIC_STUB.replace("@NAME@", "MAKE"),
                "sudo": GENERIC_STUB.replace("@NAME@", "SUDO"),
                # Any Git invocation means the installer fell back to a non-mirror source.
                "git": """#!/bin/sh
printf '%s\\n' "$*" >> "$TEST_GIT_LOG"
exit 99
""",
                "nproc": "#!/bin/sh\nprintf '1\\n'\n",
            }
            for name, content in commands.items():
                command = bin_dir / name
                with command.open("w", encoding="utf-8", newline="\n") as stream:
                    stream.write(content)
                command.chmod(0o755)

            source = INSTALLER.read_text(encoding="utf-8")
            start = source.index("install_gtest() {")
            end = source.index("\nmain() {", start)
            driver = (
                'DOWNLOAD_DIR="./downloads"\nGTEST_PKG=""\n'
                "info() { :; }\nerror() { :; }\n"
                + source[start:end]
                + "\ninstall_gtest\n"
            )
            result = subprocess.run(
                [BASH, "-s"],
                input=driver,
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
                check=False,
            )
            calls = {}
            for name, path in logs.items():
                calls[name] = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
            return result, calls

    def test_downloads_gtest_from_cann_mirror(self):
        result, calls = self.run_install_gtest()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls["curl"]), 1, calls["curl"])
        self.assertIn(GTEST_URL, calls["curl"][0])
        self.assertIn("googletest-1.14.0.tar.gz", calls["curl"][0])
        self.assertIn(GTEST_SHA256, "\n".join(calls["sha_in"]))
        self.assertEqual(len(calls["tar"]), 1, calls["tar"])
        self.assertIn("googletest-src", calls["tar"][0])
        self.assertIn("-DCMAKE_CXX_FLAGS=-fPIC", calls["cmake"][0])
        self.assertEqual(len(calls["make"]), 1, calls["make"])
        self.assertIn("install", calls["sudo"][0])
        self.assertEqual(calls["git"], [], "The installer must not use Git any more")

    def test_rejects_package_with_wrong_checksum(self):
        result, calls = self.run_install_gtest(sha_rc="1")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(calls["tar"], [], "Nothing should be extracted when the checksum fails")
        self.assertEqual(calls["git"], [], "The installer must not use Git any more")

    def test_reports_download_failure(self):
        result, calls = self.run_install_gtest(curl_http="404")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(calls["sha"], [], "Checksum verification should be skipped when the download fails")
        self.assertEqual(calls["tar"], [], "Nothing should be extracted when the download fails")
        self.assertEqual(calls["git"], [], "The installer must not use Git any more")

    def test_stops_when_extraction_fails(self):
        result, calls = self.run_install_gtest(tar_rc="1")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(calls["cmake"], [], "Configure must not run after a failed extraction")
        self.assertEqual(calls["make"], [], "Build must not run after a failed extraction")
        self.assertEqual(calls["sudo"], [], "Install must not run after a failed extraction")

    def test_stops_when_archive_layout_is_unexpected(self):
        result, calls = self.run_install_gtest(tar_layout="googletest-release-1.14.0")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(calls["cmake"], [], "Configure must not run on an unexpected archive layout")
        self.assertEqual(calls["make"], [], "Build must not run on an unexpected archive layout")
        self.assertEqual(calls["sudo"], [], "Install must not run on an unexpected archive layout")

    def test_stops_when_configure_fails(self):
        result, calls = self.run_install_gtest(cmake_rc="1")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(calls["make"], [], "Build must not run after a failed configure")
        self.assertEqual(calls["sudo"], [], "Install must not run after a failed configure")


if __name__ == "__main__":
    unittest.main()
