# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

cmake_minimum_required(VERSION 3.16)
set(CMAKE_C_COMPILER bisheng)
set(CMAKE_CXX_COMPILER bisheng)
project(moe_ep_dispatch_combine_device LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_LINK_DEPENDS_USE_LINKER FALSE)
get_filename_component(PTO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../../" ABSOLUTE)
set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
if(ASCEND_HOME_PATH STREQUAL "")
    message(FATAL_ERROR "Source the CANN environment before building")
endif()
if(EXISTS "${ASCEND_HOME_PATH}/x86_64-linux/asc")
    set(PLATFORM_ROOT "${ASCEND_HOME_PATH}/x86_64-linux")
else()
    set(PLATFORM_ROOT "${ASCEND_HOME_PATH}/aarch64-linux")
endif()

foreach(family IN ITEMS dispatch combine)
    foreach(name IN ITEMS issue epilogue)
        set(target pto_${family}_${name})
        add_library(${target} SHARED ${family}_${name}.cpp)
        target_compile_options(${target} PRIVATE
            -xcce --cce-aicore-arch=dav-c310 -std=c++17 -O2
            -Wno-macro-redefined -Wno-ignored-attributes
            "SHELL:-mllvm -cce-aicore-stack-size=0x8000")
        target_compile_definitions(${target} PRIVATE PTO_NPU_ARCH_A5 _GLIBCXX_USE_CXX11_ABI=0)
        target_include_directories(${target} BEFORE PRIVATE
            "${PTO_ROOT}/include" "${CMAKE_CURRENT_SOURCE_DIR}/.."
            "${ASCEND_HOME_PATH}/include" "${ASCEND_HOME_PATH}/pkg_inc"
            "${PLATFORM_ROOT}/asc" "${PLATFORM_ROOT}/asc/include" "${PLATFORM_ROOT}/asc/include/basic_api"
            "${PLATFORM_ROOT}/ascendc/include/basic_api")
        target_link_options(${target} PRIVATE --cce-fatobj-link)
    endforeach()
endforeach()
