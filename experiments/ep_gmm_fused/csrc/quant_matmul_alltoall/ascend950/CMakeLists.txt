# Copyright (c) 2026 Huawei Technologies Co., Ltd.

# 每台机器内的 rank 数(= 一个 UDMA 域内连续的 rank 个数),默认 16。
# "CACHE STRING" 表示它是 CMake 缓存变量:用户可以用 -DCATCCOS_HIERARCHICAL_GROUP_SIZE=8 覆盖,
# 并且设置会被 CMake 记住,下次重新配置不用再输入。
# 它最终变成 quant_matmul_alltoall.cpp 里的常量 kRanksPerNode,以及配置头文件里的 GROUP_SIZE。
set(CATCCOS_HIERARCHICAL_GROUP_SIZE 16 CACHE STRING "Consecutive ranks per UDMA domain")
# 校验:必须是 1~32 之间的正整数。正则 ^[1-9][0-9]*$ 排除了 0、负号、前导 0 和非数字;
# 不满足就直接报错终止配置。
if(NOT CATCCOS_HIERARCHICAL_GROUP_SIZE MATCHES "^[1-9][0-9]*$"
   OR CATCCOS_HIERARCHICAL_GROUP_SIZE GREATER 32)
    message(FATAL_ERROR "CATCCOS_HIERARCHICAL_GROUP_SIZE must be in [1, 32]")
endif()

# 是否开启 AscendTimer 打点(用于分析 Kernel 内部各阶段的耗时),默认 OFF。
# 开启后运行算子会在当前工作目录的 output_timer/ 下生成 CSV 计时数据。
option(ENABLE_TIMER "Enable AscendTimer profiling for QMMA" OFF)

# Dependencies.cmake validates the HNS_1825 SDK and records its compiled
# doorbell mode. Use the same settings as the core RoCE kernels.
list(APPEND COMPILE_OPTIONS
    -DCATCCOS_SHMEM_WITH_QP=1
    -DCATCCOS_HIERARCHICAL_GROUP_SIZE=${CATCCOS_HIERARCHICAL_GROUP_SIZE}
    -DASCEND_TIMER_A2A_MATMUL=1
    -DACLSHMEMI_RDMA_K_BACKEND_HNS_1825=1
    -DACLSHMEMI_HNS_1825_PI_ON_CHIP=${DEEPEP_SHMEM_HNS_1825_PI_ON_CHIP})
# 只有开启计时才追加 -DENABLE_TIMER;C++ 代码里用它做条件编译(见 CatCCOS 的 QuantA2ATimer)。
if(ENABLE_TIMER)
    list(APPEND COMPILE_OPTIONS -DENABLE_TIMER)
endif()
# 在配置阶段的输出里打印一行,方便确认这次构建实际用的取值。
message(STATUS "QMMA: group_size=${CATCCOS_HIERARCHICAL_GROUP_SIZE}, ENABLE_TIMER=${ENABLE_TIMER}")

set(QUANT_MATMUL_ALL_TO_ALL_ASC_FLAGS
    "--npu-arch=dav-3510 -mllvm -cce-aicore-stack-size=0x8000 -mllvm -cce-aicore-function-stack-size=0x8000 -mllvm -cce-aicore-record-overflow=true -mllvm -cce-aicore-addr-transform -mllvm -cce-aicore-dcci-insert-for-scalar=false")
add_sources("${QUANT_MATMUL_ALL_TO_ALL_ASC_FLAGS}")
