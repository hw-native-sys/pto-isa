# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in the root of the software repository for the full text.

cmake_minimum_required(VERSION 3.16)
project(mega_moe_aicpu LANGUAGES CXX)

if(NOT MEGA_MOE_CANN_ROOT OR NOT MEGA_MOE_BUILD_ROOT OR NOT MEGA_MOE_PACKAGE_TOOLS)
    message(FATAL_ERROR
        "MegaMoE AICPU packaging requires the CANN SDK, build root and common packaging tools from the top-level build")
endif()

add_library(mega_moe_aicpu SHARED entry.cpp producer.cpp stages.cpp metadata.cpp)
target_compile_features(mega_moe_aicpu PRIVATE cxx_std_17)
get_filename_component(megamoe_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
target_include_directories(mega_moe_aicpu PRIVATE
    "${megamoe_root}" "${megamoe_root}/../../../../include")
target_compile_definitions(mega_moe_aicpu PRIVATE PTO_NPU_ARCH_A5 _GLIBCXX_USE_CXX11_ABI=0)
target_compile_options(mega_moe_aicpu PRIVATE -O2 -fvisibility=hidden -fvisibility-inlines-hidden
    -fstack-protector-strong -Wall -Wextra)
target_link_options(mega_moe_aicpu PRIVATE -Wl,--as-needed,-z,defs,-z,relro,-z,now)

set(kernel_json "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/libmega_moe_aicpu.json")
configure_file(libmega_moe_aicpu.json "${kernel_json}" COPYONLY)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(aicpu_package "${MEGA_MOE_BUILD_ROOT}/lib/aicpu_mega_moe.tar.gz")
set(aicpu_runtime "${MEGA_MOE_BUILD_ROOT}/aicpu-runtime")
set(package_tools "${MEGA_MOE_PACKAGE_TOOLS}")
add_custom_command(
    OUTPUT "${aicpu_package}" "${aicpu_runtime}/conf/ascend_package_load.ini"
    COMMAND "${Python3_EXECUTABLE}" "${megamoe_root}/scripts/package_aicpu.py"
            --cann-root "${MEGA_MOE_CANN_ROOT}"
            --package-tools "${package_tools}"
            --library "$<TARGET_FILE:mega_moe_aicpu>"
            --kernel-json "${kernel_json}"
            --package "${aicpu_package}"
            --runtime-root "${aicpu_runtime}"
    DEPENDS mega_moe_aicpu "${kernel_json}"
            "${megamoe_root}/scripts/package_aicpu.py"
            "${package_tools}/esbc_header/esbc_header.py"
            "${package_tools}/image_pack/image_pack.py"
            "${package_tools}/image_pack/tools.py"
            "${package_tools}/image_pack/hi_platform/platform.py"
            "${package_tools}/image_pack/hi_platform/__init__.py"
            "${MEGA_MOE_CANN_ROOT}/conf/ascend_package_load.ini"
            "${MEGA_MOE_CANN_ROOT}/share/info/hcomm/version.info"
    COMMENT "Packaging MegaMoE AICPU controllers and private runtime"
    VERBATIM)
add_custom_target(mega_moe_aicpu_runtime ALL
    DEPENDS "${aicpu_package}" "${aicpu_runtime}/conf/ascend_package_load.ini")
