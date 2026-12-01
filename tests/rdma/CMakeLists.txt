cmake_minimum_required(VERSION 3.20)
project(deepep_rdma_probe LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(DEEPEP_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)

add_executable(rdma_queue_test queue_test.cpp)
target_include_directories(rdma_queue_test PRIVATE "${DEEPEP_SOURCE_DIR}/deep_ep/include")
target_compile_options(rdma_queue_test PRIVATE -Wall -Wextra -Werror -UNDEBUG)
if(CMAKE_CXX_COMPILER MATCHES "bisheng")
    target_link_libraries(rdma_queue_test PRIVATE stdc++)
endif()
enable_testing()
add_test(NAME rdma_queue_protocol COMMAND rdma_queue_test)

# Lane-exact host doubles execute the production RegTensor batch encoder.
add_executable(rdma_o3_encode_test o3_encode_test.cpp)
target_include_directories(rdma_o3_encode_test PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/o3_stubs" "${DEEPEP_SOURCE_DIR}/deep_ep/include")
target_compile_options(rdma_o3_encode_test PRIVATE -Wall -Wextra -Werror -UNDEBUG -fno-strict-aliasing)
add_test(NAME rdma_o3_wire_equivalence COMMAND rdma_o3_encode_test)

option(DEEPEP_BUILD_RDMA_PROBE "Build the Ascend950 real-device SGL probe" OFF)
if(DEEPEP_BUILD_RDMA_PROBE)
    include("${DEEPEP_SOURCE_DIR}/cmake/Dependencies.cmake")
    if(NOT CMAKE_CXX_COMPILER MATCHES "bisheng")
        message(FATAL_ERROR "Configure this standalone probe with CANN's bisheng compiler")
    endif()
    add_executable(rdma_sgl_probe main.cpp sgl_probe.cpp)
    target_include_directories(rdma_sgl_probe PRIVATE
        "${DEEPEP_SOURCE_DIR}/deep_ep/include"
        "${ASCEND_HOME_PATH}/include" "${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include"
        "${ASCEND_HOME_PATH}/compiler/tikcpp"
        "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw"
        "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/interface"
        "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/impl"
        "${SHMEM_ROOT}/include" "${SHMEM_ROOT}/src" "${SHMEM_ROOT}/src/device")
    set_source_files_properties(sgl_probe.cpp PROPERTIES COMPILE_OPTIONS
        "-xasc;--npu-arch=dav-3510;--cce-auto-infer-kernel-type=false")
    target_compile_definitions(rdma_sgl_probe PRIVATE ACLSHMEMI_RDMA_K_BACKEND_HNS_1825=1
        DEEPEP_SHMEM_HNS_1825_PI_ON_CHIP=${DEEPEP_SHMEM_HNS_1825_PI_ON_CHIP})
    target_link_options(rdma_sgl_probe PRIVATE --cce-fatobj-link)
    target_link_libraries(rdma_sgl_probe PRIVATE ascend_runtime ascendcl shmem stdc++ ${CMAKE_DL_LIBS})
endif()
