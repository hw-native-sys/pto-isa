# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------
pto_cpu_sim_st(cpu_target)

include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_INCLUDES ${PROJECT_SOURCE_DIR}/../../../include)
set(CMAKE_REQUIRED_DEFINITIONS -D__CPU_SIM -DPTO_CPU_SIM_TARGET_LINX)
check_cxx_source_compiles("#include <pto/pto-inst.hpp>
int main() {
    _Float16 h = static_cast<_Float16>(1.0f);
    __bf16 b = static_cast<__bf16>(1.0f);
    return (static_cast<float>(h) + static_cast<float>(b)) == 2.0f ? 0 : 1;
}" PTO_CPU_TARGET_HAS_LINX)
unset(CMAKE_REQUIRED_DEFINITIONS)

set(PTO_CPU_TARGET_FAMILIES a2a3 a5 legacy)
if(PTO_CPU_TARGET_HAS_LINX)
    list(APPEND PTO_CPU_TARGET_FAMILIES linx)
    target_compile_definitions(cpu_target PRIVATE PTO_CPU_TARGET_HAS_LINX=1)
endif()

foreach(family IN LISTS PTO_CPU_TARGET_FAMILIES)
    add_library(cpu_target_${family}_object OBJECT probe.cpp)
    target_include_directories(cpu_target_${family}_object PRIVATE ${PROJECT_SOURCE_DIR}/../../../include)
    target_compile_definitions(cpu_target_${family}_object PRIVATE PTO_TARGET_TEST_SYMBOL=probe_${family} NDEBUG)
    target_compile_options(cpu_target_${family}_object PRIVATE -O2)
    if(NOT family STREQUAL "legacy")
        string(TOUPPER "${family}" family_macro)
        target_compile_definitions(cpu_target_${family}_object PRIVATE PTO_CPU_SIM_TARGET_${family_macro})
        add_library(cpu_target_${family}_shared SHARED probe.cpp)
        target_include_directories(cpu_target_${family}_shared PRIVATE ${PROJECT_SOURCE_DIR}/../../../include)
        target_compile_definitions(cpu_target_${family}_shared PRIVATE
            PTO_TARGET_TEST_SYMBOL=probe_dynamic_${family} PTO_CPU_SIM_TARGET_${family_macro} NDEBUG)
        target_compile_options(cpu_target_${family}_shared PRIVATE -O2)
        target_link_libraries(cpu_target_${family}_shared PRIVATE Threads::Threads)
        target_compile_definitions(cpu_target PRIVATE
            PTO_TARGET_LIB_${family_macro}="$<TARGET_FILE:cpu_target_${family}_shared>")
        add_dependencies(cpu_target cpu_target_${family}_shared)
    endif()
    target_sources(cpu_target PRIVATE $<TARGET_OBJECTS:cpu_target_${family}_object>)
endforeach()

set(CMAKE_REQUIRED_DEFINITIONS -D__CPU_SIM -DPTO_CPU_SIM_TARGET_A5)
check_cxx_source_compiles("#include <pto/cpu/target_config.hpp>
int main() {}" PTO_CPU_TARGET_VALID)
if(NOT PTO_CPU_TARGET_VALID)
    message(FATAL_ERROR "Valid CPU target configuration did not compile")
endif()
foreach(invalid IN ITEMS BOTH BOTH_LINX NON_CPU NON_CPU_LINX NPU_ARCH NPU_FAMILY LINX_MACRO)
    if(invalid STREQUAL "BOTH")
        set(CMAKE_REQUIRED_DEFINITIONS -D__CPU_SIM -DPTO_CPU_SIM_TARGET_A5 -DPTO_CPU_SIM_TARGET_A2A3)
    elseif(invalid STREQUAL "BOTH_LINX")
        set(CMAKE_REQUIRED_DEFINITIONS -D__CPU_SIM -DPTO_CPU_SIM_TARGET_A5 -DPTO_CPU_SIM_TARGET_LINX)
    elseif(invalid STREQUAL "NON_CPU")
        set(CMAKE_REQUIRED_DEFINITIONS -DPTO_CPU_SIM_TARGET_A5)
    elseif(invalid STREQUAL "NON_CPU_LINX")
        set(CMAKE_REQUIRED_DEFINITIONS -DPTO_CPU_SIM_TARGET_LINX)
    elseif(invalid STREQUAL "NPU_ARCH")
        set(CMAKE_REQUIRED_DEFINITIONS -D__CPU_SIM -DPTO_CPU_SIM_TARGET_A5 -D__NPU_ARCH__=3101)
    elseif(invalid STREQUAL "LINX_MACRO")
        set(CMAKE_REQUIRED_DEFINITIONS -D__CPU_SIM -DPTO_CPU_SIM_TARGET_LINX -D__linx=1)
    else()
        set(CMAKE_REQUIRED_DEFINITIONS -D__CPU_SIM -DPTO_CPU_SIM_TARGET_A5 -DPTO_NPU_ARCH_A5)
    endif()
    check_cxx_source_compiles("#include <pto/cpu/target_config.hpp>
int main() {}" PTO_CPU_TARGET_ACCEPTS_${invalid})
    if(PTO_CPU_TARGET_ACCEPTS_${invalid})
        message(FATAL_ERROR "Invalid CPU target configuration ${invalid} was accepted")
    endif()
endforeach()
unset(CMAKE_REQUIRED_INCLUDES)
unset(CMAKE_REQUIRED_DEFINITIONS)
