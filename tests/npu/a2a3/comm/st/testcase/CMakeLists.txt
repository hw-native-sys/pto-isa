# --------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

function(pto_comm_st NAME)
    set(_PTO_COMM_KERNEL_SOURCE "${NAME}_kernel.cpp")
    if(ARGC GREATER 1)
        set(_PTO_COMM_KERNEL_SOURCE "${ARGV1}")
    endif()
    add_library(${NAME}_kernel SHARED ${_PTO_COMM_KERNEL_SOURCE})

    # Determine aicore arch and memory model from SOC_VERSION.
    # Default: A2A3-compatible (works on A5 hardware via backward compat).
    if(NOT DEFINED CCE_AICORE_ARCH)
        if(SOC_VERSION STREQUAL "Ascend910_9599")
            set(CCE_AICORE_ARCH "dav-c310-vec")
            set(CCE_MEMORY_MODEL "REGISTER_BASE")
        else()
            set(CCE_AICORE_ARCH "dav-c220-vec")
            set(CCE_MEMORY_MODEL "MEMORY_BASE")
        endif()
    endif()
    if(NOT DEFINED CCE_MEMORY_MODEL)
        set(CCE_MEMORY_MODEL "MEMORY_BASE")
    endif()

    target_compile_options(${NAME}_kernel PRIVATE ${CMAKE_CCE_COMPILE_OPTIONS} --cce-aicore-arch=${CCE_AICORE_ARCH} -D${CCE_MEMORY_MODEL} -std=c++17
        -Wno-non-c-typedef-for-linkage -Wno-braced-scalar-init)

    # Host-arch aware include root: x86_64 first, fallback to aarch64.
    set(PTO_TOOLKIT_DIR "${ASCEND_HOME_PATH}/x86_64-linux")
    if(NOT EXISTS "${PTO_TOOLKIT_DIR}")
        set(PTO_TOOLKIT_DIR "${ASCEND_HOME_PATH}/aarch64-linux")
    endif()

    # Newer CANN may place AscendC kernel headers under tikcpp.
    set(PTO_ASCENDC_KERNEL_INCLUDE "")
    if(EXISTS "${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel/include")
        set(PTO_ASCENDC_KERNEL_INCLUDE "${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel/include")
    elseif(EXISTS "${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel/include")
        set(PTO_ASCENDC_KERNEL_INCLUDE "${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel/include")
    endif()

    target_include_directories(${NAME}_kernel PRIVATE
        ${ASCEND_HOME_PATH}/pkg_inc/
        ${ASCEND_HOME_PATH}/pkg_inc/profiling/
        ${ASCEND_HOME_PATH}/pkg_inc/runtime/runtime
        ${PROJECT_SOURCE_DIR}/../../../../../../include
        ${PTO_TOOLKIT_DIR}/asc
        ${PTO_TOOLKIT_DIR}/asc/include
        ${PTO_TOOLKIT_DIR}/ascendc/include
        ${PTO_TOOLKIT_DIR}/ascendc/include/basic_api
        ${PTO_TOOLKIT_DIR}/include/ascendc
        ${PTO_TOOLKIT_DIR}/include/ascendc/basic_api
        ${PTO_TOOLKIT_DIR}/asc/impl/basic_api
        ${PTO_TOOLKIT_DIR}/ascendc/include/basic_api/impl
        ${PTO_TOOLKIT_DIR}/asc/include/interface
        ${PTO_TOOLKIT_DIR}/asc/include/utils
        ${PTO_ASCENDC_KERNEL_INCLUDE}
    )
    target_link_directories(${NAME}_kernel PRIVATE
        ${ASCEND_HOME_PATH}/lib64
    )
    target_link_libraries(${NAME}_kernel PRIVATE
        ${PTO_HCCL_LIB} hcomm runtime nnopbase
    )
    target_link_options(${NAME}_kernel PRIVATE --cce-fatobj-link)

    add_executable(${NAME} main.cpp)
    target_compile_options(${NAME} PRIVATE ${CMAKE_CPP_COMPILE_OPTIONS}
        -Wno-non-c-typedef-for-linkage -Wno-braced-scalar-init)
    target_include_directories(${NAME} PRIVATE
        ${PROJECT_SOURCE_DIR}/../../../../../../include
        ${PROJECT_SOURCE_DIR}/../../../../../common
    )

    target_link_directories(${NAME} PUBLIC
        ${ASCEND_HOME_PATH}/lib64
        ${ASCEND_HOME_PATH}/simulator/${SOC_VERSION}/lib
        ${ASCEND_HOME_PATH}/tools/simulator/${SOC_VERSION}/lib
    )

    target_link_libraries(${NAME} PRIVATE
        ${NAME}_kernel
        $<BUILD_INTERFACE:$<$<STREQUAL:${RUN_MODE},sim>:runtime_camodel>>
        $<BUILD_INTERFACE:$<$<STREQUAL:${RUN_MODE},npu>:runtime>>
        stdc++ ascendcl hcomm m tiling_api platform c_sec dl nnopbase GTest::gtest pthread
    )
    if(NAME IN_LIST RDMA_TESTCASES)
        if(NOT PTO_HCCP_INCLUDE_DIR AND NOT "$ENV{PTO_HCCP_INCLUDE_DIR}" STREQUAL "")
            set(PTO_HCCP_INCLUDE_DIR "$ENV{PTO_HCCP_INCLUDE_DIR}" CACHE PATH "HCCP header directory" FORCE)
        endif()
        find_path(PTO_HCCP_INCLUDE_DIR hccp.h
            HINTS "${ASCEND_HOME_PATH}/include" "${ASCEND_HOME_PATH}/pkg_inc" ENV CPATH
            PATH_SUFFIXES hccp)
        if(NOT EXISTS "${PTO_HCCP_INCLUDE_DIR}/hccp.h" OR NOT EXISTS "${PTO_HCCP_INCLUDE_DIR}/hccp_common.h")
            message(FATAL_ERROR "IN_DIE requires hccp.h and hccp_common.h matching the installed HCOMM runtime. "
                                "Set PTO_HCCP_INCLUDE_DIR to the directory containing these headers.")
        endif()
        foreach(rdma_target IN ITEMS ${NAME} ${NAME}_kernel)
            target_compile_definitions(${rdma_target} PRIVATE PTO_NPU_ARCH_A2A3 PTO_RDMA_SUPPORTED PTO_RDMA_BACKEND_IN_DIE_SUPPORTED)
            target_include_directories(${rdma_target} PRIVATE ${PTO_HCCP_INCLUDE_DIR} ${PROJECT_SOURCE_DIR}/../../../../../kernels/include ${ASCEND_HOME_PATH}/pkg_inc
                                                              ${ASCEND_HOME_PATH}/pkg_inc/aicpu)
            target_link_libraries(${rdma_target} PRIVATE ascendcl dl)
        endforeach()
        message(STATUS "PTO RDMA backend: IN_DIE")
    endif()
endfunction()


# Test case list - add new test directories here
# Aligned with SPEC: docs/en/isa/comm/README.md
set(ALL_TESTCASES
# Point-to-Point Communication (Synchronous)
tput
tget
# Point-to-Point Communication (Asynchronous)
tput_async
tput_async_batch
tput_async_notify
tget_async
# Signal-Based Synchronization
tnotify
twait
ttest
# Collective Communication
tgather
tscatter
treduce
tbroadcast
)

if(NOT DEFINED PTO_RDMA_BACKEND)
    set(PTO_RDMA_BACKEND "$ENV{PTO_RDMA_BACKEND}")
endif()
if("${PTO_RDMA_BACKEND}" STREQUAL "IN_DIE")
    set(RDMA_TESTCASES tput_async_rdma tget_async_rdma tput_async_notify_rdma)
    list(APPEND ALL_TESTCASES ${RDMA_TESTCASES})
endif()

if(TEST_CASE IN_LIST ALL_TESTCASES)
message(STATUS "run : ${TEST_CASE}")
else()
message(FATAL_ERROR "not found TEST_CASE: ${TEST_CASE}, support case is : ${ALL_TESTCASES}")
endif()


foreach(TESTCASE ${ALL_TESTCASES})
if((DEFINED TEST_CASE AND TEST_CASE STREQUAL TESTCASE) OR (NOT DEFINED TEST_CASE))
    add_subdirectory(${TESTCASE})
endif()
endforeach()
