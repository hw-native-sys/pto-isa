# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# --------------------------------------------------------------------------------
# CMake package config for PTO-ISA.
# Supports both an installed CANN package (<prefix>/<arch>-linux/lib64/cmake/pto-isa)
# and direct source-tree usage (<repo>/cmake).
#
# Usage:
#   find_package(pto-isa REQUIRED)
#   set(PTO_AUTO_CCU ON)  # optional: lower explicit __ccu__ functions
#   set_property(TARGET my_aiv PROPERTY PTO_CCU_INSTRUCTION_FUSION ON)
# The instruction-level pipeline generates <source>.ccu.hpp and <source>.aiv.cpp.

if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/../../../include/pto/pto-inst.hpp")
    get_filename_component(_pto_isa_include_dir "${CMAKE_CURRENT_LIST_DIR}/../../../include" ABSOLUTE)
elseif(EXISTS "${CMAKE_CURRENT_LIST_DIR}/../include/pto/pto-inst.hpp")
    get_filename_component(_pto_isa_include_dir "${CMAKE_CURRENT_LIST_DIR}/../include" ABSOLUTE)
else()
    message(FATAL_ERROR "pto-isa-config.cmake: cannot locate pto/pto-inst.hpp relative to ${CMAKE_CURRENT_LIST_DIR}")
endif()

set(PTO_ISA_INCLUDE_DIR "${_pto_isa_include_dir}")
set(PTO_ISA_INCLUDE_DIRS "${_pto_isa_include_dir}")

if(NOT TARGET PTO::isa)
    add_library(PTO::isa INTERFACE IMPORTED)
    set_target_properties(PTO::isa PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${_pto_isa_include_dir}"
    )
endif()

unset(_pto_isa_include_dir)

include("${CMAKE_CURRENT_LIST_DIR}/pto_ccu_fusion.cmake")
