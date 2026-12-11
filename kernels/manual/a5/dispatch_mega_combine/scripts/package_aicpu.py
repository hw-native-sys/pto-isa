#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Package the MegaMoE controller and create its process-local standard AICPU runtime view."""

import argparse
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

VENDOR = "mega_moe"


def real_directory(path):
    if path.is_symlink():
        raise RuntimeError(f"Cannot write through a directory symlink: {path}")
    path.mkdir(parents=True, exist_ok=True)


def write_file(path, data):
    if path.is_symlink():
        raise RuntimeError(f"Cannot write through a file symlink: {path}")
    path.write_bytes(data)


def mirror_children(source, destination, exceptions):
    for child in sorted(source.iterdir()):
        if child.name in exceptions:
            continue
        link = destination / child.name
        if link.is_symlink():
            if os.readlink(link) == str(child):
                continue
            link.unlink()
        elif link.exists():
            raise RuntimeError(f"Expected an SDK symlink: {link}")
        link.symlink_to(child, target_is_directory=child.is_dir())


def archive_metadata(info):
    info.uid = info.gid = info.mtime = 0
    info.uname = info.gname = ""
    return info


def package_controller(library, output, toolkit, tools):
    version_file = toolkit / "share/info/hcomm/version.info"
    version = next(
        line.split("=", 1)[1] for line in version_file.read_text().splitlines() if line.startswith("Version=")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aicpu-package-", dir=output.parent) as temporary:
        staging = Path(temporary)
        archive_root = staging / "aicpu_kernels_device"
        archive_root.mkdir()
        shutil.copy2(library, archive_root / library.name)
        digest = hashlib.sha256(library.read_bytes()).hexdigest()
        (archive_root / "bin_hash.cfg").write_text(f"{library.name}={digest}\n")
        package = staging / output.name
        with package.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode="w", format=tarfile.USTAR_FORMAT) as archive:
                archive.add(archive_root, arcname="aicpu_kernels_device", filter=archive_metadata)

        # The official unsigned flow adds ESBC and outer image headers, without CMS data.
        common = [
            "-raw_img",
            str(package),
            "-out_img",
            str(package),
            "-version",
            version,
            "-nvcnt",
            "0",
            "-tag",
            "ascend_aicpu",
        ]
        for tool in ("esbc_header/esbc_header.py", "image_pack/image_pack.py"):
            subprocess.run([sys.executable, str(tools / tool), *common], check=True)
        os.replace(package, output)


def prepare_runtime(toolkit, runtime, package, kernel_json):
    source_config = (toolkit / "conf/ascend_package_load.ini").read_bytes()
    for path in (runtime, runtime / "conf", runtime / "opp", runtime / "opp/vendors"):
        real_directory(path)
    mirror_children(toolkit, runtime, {"conf", "opp"})
    mirror_children(toolkit / "conf", runtime / "conf", {"ascend_package_load.ini"})
    mirror_children(toolkit / "opp", runtime / "opp", {"vendors"})
    mirror_children(toolkit / "opp/vendors", runtime / "opp/vendors", {VENDOR})
    vendor = runtime / "opp/vendors" / VENDOR
    for path in (vendor, vendor / "aicpu", vendor / "aicpu/config", vendor / "aicpu/kernel"):
        real_directory(path)
    write_file(vendor / "aicpu/kernel" / package.name, package.read_bytes())
    write_file(vendor / "aicpu/config" / kernel_json.name, kernel_json.read_bytes())
    addition = (
        f"name:{package.name}\n"
        "install_path:2\n"
        "optional:true\n"
        f"package_path:opp/vendors/{VENDOR}/aicpu/kernel\n"
        "load_as_per_soc:false\n"
    ).encode()
    write_file(runtime / "conf/ascend_package_load.ini", source_config.rstrip(b"\n") + b"\n" + addition)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cann-root", type=Path, required=True)
    parser.add_argument("--package-tools", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--kernel-json", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    args = parser.parse_args()
    toolkit = args.cann_root.resolve(strict=True)
    runtime = args.runtime_root.absolute()
    if toolkit == runtime.resolve():
        raise ValueError("The AICPU runtime view must be separate from the real CANN installation")
    package = args.package.absolute()
    package_controller(args.library.resolve(strict=True), package, toolkit, args.package_tools.resolve(strict=True))
    prepare_runtime(toolkit, runtime, package, args.kernel_json.resolve(strict=True))
    print(f"MegaMoE AICPU unsigned development package: {package}")
    print(f"MegaMoE AICPU runtime: {runtime}")


if __name__ == "__main__":
    main()
