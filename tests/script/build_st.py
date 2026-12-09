# --------------------------------------------------------------------------------
# coding=utf-8
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

import os
import sys
import subprocess
import shutil
import argparse


def build_project(source_dir, build_dir, cmake_options):
    subprocess.run(["cmake", "-S", source_dir, "-B", build_dir, *cmake_options], check=True)

    build_cmd = ["cmake", "--build", build_dir]
    if "CMAKE_BUILD_PARALLEL_LEVEL" not in os.environ:
        build_cmd.extend(["--parallel", str(os.cpu_count() or 4)])
    subprocess.run(build_cmd, check=True)


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="执行st脚本")
    parser.add_argument("-r", "--run-mode", required=True, help="运行模式（如 sim or npu)")
    parser.add_argument(
        "-v",
        "--soc-version",
        required=True,
        help="SOC版本 只支持 a3 / a5 / a6 / a6r2 / kirinX90 / kirin9030 / kirin9050",
    )
    parser.add_argument("-t", "--testcase", required=True, help="需要执行的用例")
    parser.add_argument("-g", "--gtest_filter", required=False, help="可选 需要执行的具体case名")
    parser.add_argument("-a", "--auto-mode-enable", action="store_true", help="开启auto模式")

    args = parser.parse_args()
    args.soc_version = args.soc_version.lower()
    supported = {"a3", "a5", "a6", "a6r2", "kirinx90", "kirin9030", "kirin9050"}
    if args.soc_version not in supported:
        raise SystemExit(f"unsupported soc-version '{args.soc_version}', expect one of: {sorted(supported)}")

    default_soc_version = "Ascend910B1"
    if args.soc_version == "a5":
        default_soc_version = "Ascend950PR_9599"
    elif args.soc_version == "kirinx90":
        default_soc_version = "KirinX90"
    elif args.soc_version == "kirin9030":
        default_soc_version = "Kirin9030"
    elif args.soc_version == "kirin9050":
        default_soc_version = "Kirin9050"
    elif args.soc_version == "a6":
        default_soc_version = "dav_9201"
    elif args.soc_version == "a6r2":
        default_soc_version = "dav_9202"
    default_cases = "all"
    if args.gtest_filter != None:
        default_cases = args.gtest_filter

    try:
        # 获取当前脚本（run_st.py）的绝对路径
        script_path = os.path.abspath(__file__)
        target_dir = os.path.dirname(os.path.dirname(script_path))

        if args.soc_version == "a3":
            target_dir = target_dir + "/npu/a2a3/src/st"
        elif args.soc_version == "a6":
            target_dir = target_dir + "/npu/a6/src/st"
        elif args.soc_version == "a6r2":
            target_dir = target_dir + "/npu/a6r2/src/st"
        elif args.soc_version == "kirin9030":
            target_dir = target_dir + "/npu/kirin9030/src/st"
        elif args.soc_version == "kirinx90":
            target_dir = target_dir + "/npu/kirinX90/src/st"
        elif args.soc_version == "kirin9050":
            target_dir = target_dir + "/npu/kirin9050/src/st"
        else:  # a5
            target_dir = target_dir + "/npu/a5/src/st"

        print(f"soc_version: {args.soc_version}")
        print(f"target_dir: {target_dir}")
        if not os.path.isdir(target_dir):
            raise FileNotFoundError(f"ST tree not found for soc-version={args.soc_version}: {target_dir}")
        build_dir = os.environ.get("PTO_BUILD_DIR")
        if not build_dir:
            build_dir = os.path.join(target_dir, "build")
            if os.path.isdir(build_dir):
                shutil.rmtree(build_dir)
        elif not os.path.isabs(build_dir):
            build_dir = os.path.join(target_dir, build_dir)

        st_options = [
            f"-DRUN_MODE={args.run_mode}",
            f"-DSOC_VERSION={default_soc_version}",
            f"-DTEST_CASE={args.testcase}",
        ]
        if args.auto_mode_enable:
            st_options.append("-DAUTO_MODE=ON")
        build_project(target_dir, build_dir, st_options)
        print("build success")

    except Exception as e:
        print(f"run failed: {str(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
