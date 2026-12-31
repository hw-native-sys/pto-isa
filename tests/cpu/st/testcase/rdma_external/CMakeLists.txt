# --------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

pto_cpu_sim_st(rdma_external)
target_include_directories(rdma_external PRIVATE ${PROJECT_SOURCE_DIR}/../../../pkg_inc)
target_compile_definitions(rdma_external PRIVATE PTO_RDMA_SUPPORTED PTO_RDMA_BACKEND_IN_DIE_SUPPORTED)

# The AICPU consumer gets only the public include directory.
include(CheckIncludeFileCXX)
set(CMAKE_REQUIRED_INCLUDES "${PROJECT_SOURCE_DIR}/../../../include")
set(PTO_RDMA_EXTERNAL_HEADER "pto/comm/async/rdma/rdma_external.hpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_REQUIRED_INCLUDES}/${PTO_RDMA_EXTERNAL_HEADER}")
unset(PTO_RDMA_EXTERNAL_HEADER_OK CACHE)
check_include_file_cxx("${PTO_RDMA_EXTERNAL_HEADER}" PTO_RDMA_EXTERNAL_HEADER_OK)
unset(CMAKE_REQUIRED_INCLUDES)
if(NOT PTO_RDMA_EXTERNAL_HEADER_OK)
    message(FATAL_ERROR "rdma_external.hpp must compile with the public include directory alone")
endif()
