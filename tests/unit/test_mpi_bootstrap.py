# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run the host MPI bootstrap without a device, MPI installation or CANN SDK."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(shutil.which("c++"), "Requires a C++17 compiler")
class TestMpiBootstrap(unittest.TestCase):
    def test_root_info_exchange(self):
        source = Path(__file__).with_name("mpi_bootstrap.cpp")
        repo = source.parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Keep the minimal SDK and context stubs local to this translation unit.
            for header in (
                "securec.h",
                "acl/acl.h",
                "hccl/hccl.h",
                "hccl/hccl_types.h",
                "communication/host/comm_context_data.hpp",
                "pto/comm/logger/host_log.hpp",
            ):
                stub = root / header
                stub.parent.mkdir(parents=True, exist_ok=True)
                stub.touch()
            exe = root / "mpi_bootstrap"
            subprocess.run(
                ["c++", "-std=c++17", "-I", root, "-I", repo / "kernels/include", source, "-o", exe], check=True
            )
            subprocess.run([exe], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
