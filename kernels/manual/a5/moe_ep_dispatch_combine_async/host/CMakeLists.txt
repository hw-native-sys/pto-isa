# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

get_filename_component(PTO_ROOT "${PROJECT_SOURCE_DIR}/../../../.." ABSOLUTE)
set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
set(MPICH_ROOT "$ENV{MPICH_ROOT}")
if(ASCEND_HOME_PATH STREQUAL "" OR MPICH_ROOT STREQUAL "")
    message(FATAL_ERROR "Source the CANN environment and set MPICH_ROOT before building")
endif()
if(EXISTS "${ASCEND_HOME_PATH}/x86_64-linux/asc")
    set(PLATFORM_ROOT "${ASCEND_HOME_PATH}/x86_64-linux")
else()
    set(PLATFORM_ROOT "${ASCEND_HOME_PATH}/aarch64-linux")
endif()

set(PTO_DEVICE_LIB_DIR "${PROJECT_SOURCE_DIR}/build/cce" CACHE PATH "Device kernel library directory")
set(KERNEL_LIBRARIES)
foreach(family IN ITEMS dispatch combine)
    foreach(name IN ITEMS issue epilogue)
        set(target pto_${family}_${name})
        add_library(${target} SHARED IMPORTED)
        set_target_properties(${target} PROPERTIES
            IMPORTED_LOCATION "${PTO_DEVICE_LIB_DIR}/lib${target}.so")
        list(APPEND KERNEL_LIBRARIES ${target})
    endforeach()
endforeach()

add_executable(moe_ep_dispatch_combine_async main.cpp combine_runner.cpp runtime.cpp)
target_compile_definitions(moe_ep_dispatch_combine_async PRIVATE PTO_NPU_ARCH_A5)
target_compile_options(moe_ep_dispatch_combine_async PRIVATE -O2)
target_include_directories(moe_ep_dispatch_combine_async PRIVATE
    "${PROJECT_SOURCE_DIR}" "${PTO_ROOT}/include"
    "${ASCEND_HOME_PATH}/include" "${ASCEND_HOME_PATH}/pkg_inc"
    "${PLATFORM_ROOT}/asc" "${PLATFORM_ROOT}/asc/include" "${PLATFORM_ROOT}/asc/include/basic_api"
    "${PLATFORM_ROOT}/ascendc/include/highlevel_api" "${PLATFORM_ROOT}/ascendc/include/basic_api"
    "${MPICH_ROOT}/include")
target_link_directories(moe_ep_dispatch_combine_async PRIVATE
    "${ASCEND_HOME_PATH}/lib64" "${MPICH_ROOT}/lib")
target_link_libraries(moe_ep_dispatch_combine_async PRIVATE
    ${KERNEL_LIBRARIES} ascendcl hcomm c_sec runtime pthread dl "${MPICH_ROOT}/lib/libmpi.so")
set_target_properties(moe_ep_dispatch_combine_async PROPERTIES
    BUILD_RPATH "${ASCEND_HOME_PATH}/lib64;${MPICH_ROOT}/lib;${PTO_DEVICE_LIB_DIR}")
