# Copyright (c) 2026 Huawei Technologies Co., Ltd.

if(NOT ALLTOALL_MATMUL_SOURCE_PATH)
    set(ALLTOALL_MATMUL_SOURCE_PATH "${PROJECT_SOURCE_DIR}/third-party/alltoall_matmul")
endif()
execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
    WORKING_DIRECTORY "${ALLTOALL_MATMUL_SOURCE_PATH}"
    OUTPUT_VARIABLE ALLTOALL_REV OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE ALLTOALL_STATUS)
if(NOT ALLTOALL_STATUS EQUAL 0 OR NOT ALLTOALL_REV STREQUAL "6331f052b5dcce22080cafc7b82e207fadd23440")
    message(FATAL_ERROR "Run scripts/prepare_ep_gmm_fused_dependencies.sh to prepare AllToAll MatMul sources")
endif()
# Directory-local paths: existing GMM targets keep their original source and CATLASS versions.
list(REMOVE_ITEM INCLUDE_DIRECTORIES
    ${PROJECT_SOURCE_DIR}/experiments/ep_gmm_fused/csrc/catccos_overlay/include
    ${CATCCOS_INCLUDE_DIR} ${CATCCOS_CATLASS_INCLUDE_DIR} ${CATCCOS_TOOLS_INCLUDE_DIR} ${CATCCOS_UTILS_INCLUDE_DIR})
list(APPEND INCLUDE_DIRECTORIES
    ${ALLTOALL_MATMUL_SOURCE_PATH}/include
    ${ALLTOALL_MATMUL_SOURCE_PATH}/3rdparty/catlass/include
    ${ALLTOALL_MATMUL_SOURCE_PATH}/tools
    ${ALLTOALL_MATMUL_SOURCE_PATH}/utils
    ${ALLTOALL_MATMUL_SOURCE_PATH}/examples/ascend950_alltoall_matmul_fused)

set(EP_GMM_FUSED_ALLTOALL_GROUP_SIZE 16 CACHE STRING "Consecutive ranks in each AllToAll MatMul UDMA group")
if(NOT EP_GMM_FUSED_ALLTOALL_GROUP_SIZE MATCHES "^(1|2|4|8|16)$")
    message(FATAL_ERROR "EP_GMM_FUSED_ALLTOALL_GROUP_SIZE must be 1, 2, 4, 8 or 16")
endif()
# The parent admits only a manifest-verified HNS_1825 SDK. Use that same
# doorbell ABI for these inline device headers, including single-group runs.
list(APPEND COMPILE_OPTIONS
    -DACLSHMEMI_RDMA_K_BACKEND_HNS_1825=1
    -DACLSHMEMI_HNS_1825_PI_ON_CHIP=${DEEPEP_SHMEM_HNS_1825_PI_ON_CHIP}
    -DCATCCOS_MXFP8_ALLTOALL_GROUP_SIZE=${EP_GMM_FUSED_ALLTOALL_GROUP_SIZE})
add_sources("--npu-arch=dav-3510 -mllvm -cce-aicore-stack-size=0x8000 -mllvm -cce-aicore-function-stack-size=0x8000 -mllvm -cce-aicore-record-overflow=true -mllvm -cce-aicore-addr-transform -mllvm -cce-aicore-dcci-insert-for-scalar=false")
install(FILES "${ALLTOALL_MATMUL_SOURCE_PATH}/LICENSE"
    DESTINATION ${EP_GMM_FUSED_INSTALL_DIR}/licenses/alltoall_matmul)
install(FILES "${ALLTOALL_MATMUL_SOURCE_PATH}/3rdparty/catlass/LICENSE"
    DESTINATION ${EP_GMM_FUSED_INSTALL_DIR}/licenses/alltoall_matmul/catlass)
