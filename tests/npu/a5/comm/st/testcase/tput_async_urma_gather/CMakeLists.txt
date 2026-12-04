pto_comm_st(tput_async_urma_gather)

add_library(urma_gather_cube_compile OBJECT urma_gather_cube_compile.cpp)
target_compile_options(urma_gather_cube_compile PRIVATE ${CMAKE_CCE_COMPILE_OPTIONS}
    --cce-aicore-arch=dav-c310-cube --cce-aicore-only -DREGISTER_BASE)
add_dependencies(tput_async_urma_gather_kernel urma_gather_cube_compile)

if(PTO_URMA_GATHER_FORCE_SIMT)
    target_compile_definitions(tput_async_urma_gather_kernel PRIVATE PTO_URMA_GATHER_FORCE_SIMT)
endif()
