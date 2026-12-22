# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

get_filename_component(_pto_repo_root "${CMAKE_CURRENT_LIST_DIR}/../../../../.." ABSOLUTE)

get_directory_property(_linx_msgb_saved_opts COMPILE_OPTIONS)
set(_linx_msgb_c_opts "${_linx_msgb_saved_opts}")
list(REMOVE_ITEM _linx_msgb_c_opts "-std=c++${CMAKE_CXX_STANDARD}")
set_directory_properties(PROPERTIES COMPILE_OPTIONS "${_linx_msgb_c_opts}")

add_library(linx_msgb_c_probe STATIC msgb_c_probe.c)
target_compile_options(linx_msgb_c_probe PRIVATE -std=c11 -O2 -Wall -Wextra)
target_include_directories(linx_msgb_c_probe PRIVATE
    "${_pto_repo_root}/include"
    "${_pto_repo_root}/include/common"
)

set_directory_properties(PROPERTIES COMPILE_OPTIONS "${_linx_msgb_saved_opts}")

pto_cpu_sim_st(linx_msgb)
target_link_libraries(linx_msgb PRIVATE linx_msgb_c_probe)
