# --------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

function(pto_cpu_sim_comm_st NAME)
    set(FILES_LIST main.cpp)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${NAME}_kernel.cpp)
        list(APPEND FILES_LIST ${NAME}_kernel.cpp)
    endif()
    add_executable(${NAME} ${FILES_LIST})
    target_compile_options(${NAME} PRIVATE ${CMAKE_CPP_COMPILE_OPTIONS} -std=c++${CMAKE_CXX_STANDARD})
    # CPU-SIM has no real URMA NIC; the CPU comm layer simulates it. Enable the
    # URMA code paths only for the URMA testcases so the general CPU ST suite
    # (which asserts PTO_URMA_SUPPORTED is off for CPU target selection) stays clean.
    if(NAME MATCHES "urma")
        target_compile_definitions(${NAME} PRIVATE PTO_URMA_SUPPORTED)
        find_path(PTO_SECUREC_INCLUDE_DIR securec.h HINTS "$ENV{ASCEND_HOME_PATH}/include")
        find_library(PTO_SECUREC_LIBRARY NAMES c_sec securec HINTS "$ENV{ASCEND_HOME_PATH}/lib64")
        if(NOT PTO_SECUREC_INCLUDE_DIR OR NOT PTO_SECUREC_LIBRARY)
            message(FATAL_ERROR
                "CPU-SIM URMA requires securec. Set PTO_SECUREC_INCLUDE_DIR and PTO_SECUREC_LIBRARY, "
                "or source the CANN set_env.sh before configuring.")
        endif()
        target_include_directories(${NAME} SYSTEM PRIVATE "${PTO_SECUREC_INCLUDE_DIR}")
        target_link_libraries(${NAME} PRIVATE "${PTO_SECUREC_LIBRARY}")
    endif()
    target_include_directories(${NAME} PRIVATE
        ${PROJECT_SOURCE_DIR}/../../../../include/
        ${PROJECT_SOURCE_DIR}/../../../../include/common
        ${PROJECT_SOURCE_DIR}/../../stubs
        ${PROJECT_SOURCE_DIR}/../../../common
    )
    target_link_libraries(${NAME} PRIVATE
        ${PTO_CPU_SIM_GTEST_MAIN_TARGET}
        Threads::Threads
    )
    if (UNIX)
        target_link_libraries(${NAME} PRIVATE m)
    endif()
    if (UNIX AND NOT APPLE)
        target_link_libraries(${NAME} PRIVATE dl)
    endif()
endfunction()

find_package(Threads REQUIRED)

set(ALL_TESTCASES
tccu_convergence
tscatter
tgather
tget_async_urma
tput_async_notify_urma
tput_async_urma
linx_msgb
linx_gqm_pubsub
)

foreach(TESTCASE ${ALL_TESTCASES})
    if(NOT DEFINED TEST_CASE OR TEST_CASE STREQUAL "${TESTCASE}")
        add_subdirectory(${TESTCASE})
    endif()
endforeach()
