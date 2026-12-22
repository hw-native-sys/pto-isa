# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

get_filename_component(_pto_repo_root "${CMAKE_CURRENT_LIST_DIR}/../../../../../.." ABSOLUTE)
set(_linx_gqm_src_dir "${_pto_repo_root}/tests/cpu/st/testcase/linx_gqm_pubsub")

add_executable(linx_gqm_pubsub
    "${_linx_gqm_src_dir}/main.cpp"
    "${_linx_gqm_src_dir}/linx_gqm_pubsub_kernel.cpp"
)
target_compile_options(linx_gqm_pubsub PRIVATE ${CMAKE_CPP_COMPILE_OPTIONS} -std=c++${CMAKE_CXX_STANDARD})
target_include_directories(linx_gqm_pubsub PRIVATE
    "${_pto_repo_root}/include"
    "${_pto_repo_root}/include/common"
    "${_linx_gqm_src_dir}"
)
target_link_libraries(linx_gqm_pubsub PRIVATE
    ${PTO_CPU_SIM_GTEST_MAIN_TARGET}
    Threads::Threads
)
if (UNIX)
    target_link_libraries(linx_gqm_pubsub PRIVATE m)
endif()
if (UNIX AND NOT APPLE)
    target_link_libraries(linx_gqm_pubsub PRIVATE dl)
endif()

include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_INCLUDES "${_pto_repo_root}/include")
set(CMAKE_REQUIRED_DEFINITIONS -D__CPU_SIM -DPTO_CPU_SIM_TARGET_LINX)
set(CMAKE_REQUIRED_FLAGS "-std=c++${CMAKE_CXX_STANDARD}")
check_cxx_source_compiles("#include <pto/pto-inst.hpp>
int main() {
    pto::Tile<pto::Location::Vec, float, 1, 32> t;
    (void)t;
    return 0;
}" PTO_LINX_COLLECTIVE_HAS_LINX_TARGET)
unset(CMAKE_REQUIRED_INCLUDES)
unset(CMAKE_REQUIRED_DEFINITIONS)
unset(CMAKE_REQUIRED_FLAGS)

if(PTO_LINX_COLLECTIVE_HAS_LINX_TARGET)
    add_library(linx_gqm_pubsub_linx_target OBJECT "${_linx_gqm_src_dir}/linx_gqm_pubsub_kernel.cpp")
    target_compile_options(linx_gqm_pubsub_linx_target PRIVATE
        ${CMAKE_CPP_COMPILE_OPTIONS}
        -std=c++${CMAKE_CXX_STANDARD}
        -ffp-contract=off
    )
    target_compile_definitions(linx_gqm_pubsub_linx_target PRIVATE
        PTO_CPU_SIM_TARGET_LINX
        LINX_GQM_BUILD_LINX_TARGET_OBJECT=1
    )
    target_include_directories(linx_gqm_pubsub_linx_target PRIVATE
        "${_pto_repo_root}/include"
        "${_pto_repo_root}/include/common"
        "${_linx_gqm_src_dir}"
    )
    target_compile_definitions(linx_gqm_pubsub PRIVATE PTO_LINX_COLLECTIVE_HAS_LINX_TARGET=1)
    target_sources(linx_gqm_pubsub PRIVATE $<TARGET_OBJECTS:linx_gqm_pubsub_linx_target>)
endif()
