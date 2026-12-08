# Copyright (c) 2026 Huawei Technologies Co., Ltd.

# The local AllToAllV/GMM overlay is specific to those operators.
# AllToAll MatMul uses the shared dependency's unmodified library headers.
list(REMOVE_ITEM INCLUDE_DIRECTORIES
    ${PROJECT_SOURCE_DIR}/experiments/ep_gmm_fused/csrc/catccos_overlay/include)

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
