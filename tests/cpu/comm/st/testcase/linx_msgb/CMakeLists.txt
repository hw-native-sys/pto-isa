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
set(_linx_msgb_src_dir "${_pto_repo_root}/tests/cpu/st/testcase/linx_msgb")

get_directory_property(_linx_msgb_saved_opts COMPILE_OPTIONS)
set(_linx_msgb_c_opts "${_linx_msgb_saved_opts}")
list(REMOVE_ITEM _linx_msgb_c_opts "-std=c++${CMAKE_CXX_STANDARD}")
set_directory_properties(PROPERTIES COMPILE_OPTIONS "${_linx_msgb_c_opts}")

add_library(linx_msgb_c_probe STATIC "${_linx_msgb_src_dir}/msgb_c_probe.c")
target_compile_options(linx_msgb_c_probe PRIVATE -std=c11 -O2 -Wall -Wextra)
target_include_directories(linx_msgb_c_probe PRIVATE
    "${_pto_repo_root}/include"
    "${_pto_repo_root}/include/common"
    "${_linx_msgb_src_dir}"
)

set_directory_properties(PROPERTIES COMPILE_OPTIONS "${_linx_msgb_saved_opts}")

add_executable(linx_msgb "${_linx_msgb_src_dir}/main.cpp")
target_compile_options(linx_msgb PRIVATE ${CMAKE_CPP_COMPILE_OPTIONS} -std=c++${CMAKE_CXX_STANDARD})
target_include_directories(linx_msgb PRIVATE
    "${_pto_repo_root}/include"
    "${_pto_repo_root}/include/common"
    "${_linx_msgb_src_dir}"
)
target_link_libraries(linx_msgb PRIVATE
    linx_msgb_c_probe
    ${PTO_CPU_SIM_GTEST_MAIN_TARGET}
    Threads::Threads
)
if (UNIX)
    target_link_libraries(linx_msgb PRIVATE m)
endif()
if (UNIX AND NOT APPLE)
    target_link_libraries(linx_msgb PRIVATE dl)
endif()
