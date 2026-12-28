# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the real SDMA workspace headers without an Ascend device or CANN installation."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(shutil.which("c++"), "Requires a C++17 compiler")
class TestSdmaWorkspace(unittest.TestCase):
    def test_init_failure_and_retry(self):
        source = Path(__file__).with_name("sdma_workspace.cpp")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # The translation unit supplies the ACL and logging stubs. Do not expose
            # fake SDK headers on the include path of any other test.
            for header in ("acl/acl.h", "acl/acl_base.h", "pto/comm/logger/host_log.hpp"):
                stub = root / header
                stub.parent.mkdir(parents=True, exist_ok=True)
                stub.touch()
            exe = root / "sdma_workspace"
            subprocess.run(
                ["c++", "-std=c++17", "-I", root, "-I", source.parents[2] / "include", source, "-o", exe],
                check=True,
            )
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
