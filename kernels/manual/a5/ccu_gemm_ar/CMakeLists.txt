# --------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
# --------------------------------------------------------------------------------
# Explicit CCU function and its generated AIV submission entry.

cmake_minimum_required(VERSION 3.16)

set(CMAKE_COMPILER bisheng)
set(CMAKE_C_COMPILER ${CMAKE_COMPILER})
set(CMAKE_CXX_COMPILER ${CMAKE_COMPILER})

project(ccu_gemm_ar)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "Cannot find ASCEND_HOME_PATH, please run set_env.sh.")
else()
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
endif()
if(DEFINED ENV{ASCEND_DRIVER_PATH})
    set(ASCEND_DRIVER_PATH $ENV{ASCEND_DRIVER_PATH})
else()
    set(ASCEND_DRIVER_PATH /usr/local/Ascend/driver)
endif()

add_compile_options(-D_FORTIFY_SOURCE=2 -O2 -std=c++17 -Wno-macro-redefined -Wno-ignored-attributes -fstack-protector-strong)
add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0 PTO_NPU_ARCH_A5)
add_link_options(-s -Wl,-z,relro -Wl,-z,now)

set(CMAKE_CCE_COMPILE_OPTIONS
    -xcce
    -Xhost-start -Xhost-end
    "SHELL:-mllvm -cce-aicore-stack-size=0x8000"
    "SHELL:-mllvm -cce-aicore-function-stack-size=0x8000"
    "SHELL:-mllvm -cce-aicore-record-overflow=true"
    "SHELL:-mllvm -cce-aicore-addr-transform"
    "SHELL:-mllvm -cce-aicore-dcci-insert-for-scalar=false"
)
set(CMAKE_CPP_COMPILE_OPTIONS -xc++ "SHELL:-include stdint.h" "SHELL:-include stddef.h")

if(EXISTS ${ASCEND_HOME_PATH}/x86_64-linux/asc)
    set(ASCEND_KERNEL_PLATFORM_ROOT ${ASCEND_HOME_PATH}/x86_64-linux)
elseif(EXISTS ${ASCEND_HOME_PATH}/aarch64-linux/asc)
    set(ASCEND_KERNEL_PLATFORM_ROOT ${ASCEND_HOME_PATH}/aarch64-linux)
else()
    message(FATAL_ERROR "Cannot find Ascend kernel include root")
endif()
if(EXISTS ${ASCEND_KERNEL_PLATFORM_ROOT}/lib64)
    set(ASCEND_LIB_ROOT ${ASCEND_KERNEL_PLATFORM_ROOT}/lib64)
else()
    set(ASCEND_LIB_ROOT ${ASCEND_HOME_PATH}/lib64)
endif()
if(EXISTS ${ASCEND_KERNEL_PLATFORM_ROOT}/pkg_inc)
    set(ASCEND_PKG_INC_ROOT ${ASCEND_KERNEL_PLATFORM_ROOT}/pkg_inc)
else()
    set(ASCEND_PKG_INC_ROOT ${ASCEND_HOME_PATH}/pkg_inc)
endif()

get_filename_component(PTO_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
set(PTO_INCLUDE_DIR ${PTO_REPO_ROOT}/include)
set(KERNEL_INCLUDE_DIRS
    ${PTO_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_KERNEL_PLATFORM_ROOT}/asc
    ${ASCEND_KERNEL_PLATFORM_ROOT}/asc/include
    ${ASCEND_KERNEL_PLATFORM_ROOT}/ascendc/include/basic_api
    ${ASCEND_KERNEL_PLATFORM_ROOT}/include/ascendc/basic_api
    ${ASCEND_KERNEL_PLATFORM_ROOT}/asc/impl/basic_api
    ${ASCEND_KERNEL_PLATFORM_ROOT}/ascendc/include/basic_api/impl
    ${ASCEND_KERNEL_PLATFORM_ROOT}/asc/include/interface
    ${ASCEND_KERNEL_PLATFORM_ROOT}/asc/include/utils
)

include("${PTO_REPO_ROOT}/cmake/pto_ccu_fusion.cmake")
function(add_ccu_gemm_ar_kernel target arch)
    add_library(${target} SHARED ${ARGN})
    target_compile_options(${target} PRIVATE
        ${CMAKE_CCE_COMPILE_OPTIONS}
        --cce-aicore-arch=${arch}
        -DREGISTER_BASE
        -std=c++17
        -Wno-non-c-typedef-for-linkage
        -Wno-braced-scalar-init)
    target_include_directories(${target} PRIVATE ${KERNEL_INCLUDE_DIRS})
    target_link_directories(${target} PRIVATE ${ASCEND_LIB_ROOT})
    target_link_libraries(${target} PRIVATE runtime)
    target_link_options(${target} PRIVATE --cce-fatobj-link)
endfunction()

add_ccu_gemm_ar_kernel(ccu_gemm_ar_cube dav-c310-cube compute.cpp)
if(PTO_CCU_INSTRUCTION_FUSION)
    add_ccu_gemm_ar_kernel(ccu_gemm_ar_aiv dav-c310-vec inline_aiv_kernel.cpp)
else()
    add_ccu_gemm_ar_kernel(ccu_gemm_ar_aiv dav-c310-vec aiv_kernel.cpp)
    set_property(TARGET ccu_gemm_ar_aiv PROPERTY PTO_AUTO_CCU ON)
endif()

set(_HCOMM_PUBLIC_INCLUDE "")
foreach(_cand ${ASCEND_HOME_PATH}/include ${ASCEND_KERNEL_PLATFORM_ROOT}/include ${ASCEND_PKG_INC_ROOT})
    if(EXISTS "${_cand}/hcomm/ccu/ccu_launch.h")
        set(_HCOMM_PUBLIC_INCLUDE ${_cand})
        break()
    endif()
endforeach()

add_executable(ccu_gemm_ar main.cpp)
target_compile_definitions(ccu_gemm_ar PRIVATE PTO_CCU_GEMM_AR_CASE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(PTO_CCU_INSTRUCTION_FUSION)
    target_compile_definitions(ccu_gemm_ar PRIVATE PTO_CCU_INSTRUCTION_FUSION)
endif()
target_compile_options(ccu_gemm_ar PRIVATE ${CMAKE_CPP_COMPILE_OPTIONS} -Wno-non-c-typedef-for-linkage -Wno-braced-scalar-init)
target_include_directories(ccu_gemm_ar BEFORE PRIVATE
    ${PTO_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/hccl
    ${ASCEND_HOME_PATH}/include/hcomm
    ${ASCEND_HOME_PATH}/include/hcomm/ccu
    ${_HCOMM_PUBLIC_INCLUDE}
    ${_HCOMM_PUBLIC_INCLUDE}/hcomm/ccu
    ${ASCEND_PKG_INC_ROOT}
    ${ASCEND_PKG_INC_ROOT}/hcomm/ccu
    ${ASCEND_DRIVER_PATH}/kernel/inc)
target_link_directories(ccu_gemm_ar PRIVATE ${ASCEND_LIB_ROOT} ${ASCEND_HOME_PATH}/lib64)
target_link_libraries(ccu_gemm_ar PRIVATE
    ccu_gemm_ar_cube ccu_gemm_ar_aiv stdc++ ascendcl hccl hcomm runtime c_sec m dl pthread)

include(CTest)
if(BUILD_TESTING)
    add_executable(ccu_gemm_ar_verify_test verify_output_test.cpp)
    add_test(NAME ccu_gemm_ar_verify_output COMMAND ccu_gemm_ar_verify_test)
endif()
