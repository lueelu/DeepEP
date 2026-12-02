# Copyright (c) 2026 Huawei Technologies Co., Ltd.

# ============================================================================
# QuantMatmulAllToAll(简称 QMMA)算子的构建脚本
# ----------------------------------------------------------------------------
# 本目录只有一个源文件 quant_matmul_alltoall.cpp。它既包含 Host(CPU)侧代码,又包含从 CatCCOS 头文件
# 实例化出来的设备 Kernel,所以必须用昇腾的编译器(Bisheng)按设备代码方式编译。
# 本脚本做三件事:
#   1. 定义并校验两个构建选项:CATCCOS_HIERARCHICAL_GROUP_SIZE(每台机器的卡数)和 ENABLE_TIMER(计时)
#   2. 把这些选项变成 -D 宏定义,追加到 COMPILE_OPTIONS(编译选项列表)里
#   3. 调用父级 CMake 提供的 add_sources,把本目录的 .cpp 加入构建,并指定设备编译参数
# 打 wheel 时可以用同名环境变量传入这两个选项,详见 experiments/ep_gmm_fused/README.md。
# ============================================================================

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
# ---- 追加编译宏定义(-DXXX=YYY 表示给源码增加一个预处理宏 XXX,值为 YYY)----
#   CATCCOS_SHMEM_WITH_QP=1
#       标记 CatCCOS 走"多队列对(QP)"数据通路:QP0..N-1 都用来传数据。
#   CATCCOS_HIERARCHICAL_GROUP_SIZE=<N>
#       上面那个选项的值,传给 C++ 代码。
#   ASCEND_TIMER_A2A_MATMUL=1
#       给 AscendTimer 标识当前算子类型(AllToAll + MatMul),与 CatCCOS 示例保持一致。
#   ACLSHMEMI_RDMA_K_BACKEND_HNS_1825=1
#       RDMA 后端使用 HNS_1825 网卡。SHMEM 的头文件不会自己导出后端宏,而多 QP RoCE 的静态断言和
#       设备端的后端选择都依赖它,所以必须在这里显式定义。
#   ACLSHMEMI_HNS_1825_PI_ON_CHIP=<0 或 1>
#       HNS_1825 网卡固件的"门铃"模式:1 = PI_ON_CHIP(片上门铃),0 = LEGACY(传统模式)。
#       取值来自主构建的 DEEPEP_SHMEM_HNS_1825_PI_ON_CHIP,与其它 RoCE Kernel 保持一致。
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

# ---- 设备编译参数(传给昇腾编译器的后端选项,-mllvm 表示把后面的选项透传给 LLVM 后端)----
#   --npu-arch=dav-3510
#       目标芯片架构 dav-3510(即 Ascend950)。
#   -cce-aicore-stack-size=0x8000
#       AI Core 的栈大小 32 KiB(0x8000 = 32768 字节)。
#   -cce-aicore-function-stack-size=0x8000
#       单个函数的栈帧大小上限 32 KiB。
#   -cce-aicore-record-overflow=true
#       记录(栈)溢出信息,便于排查栈相关的问题。
#   -cce-aicore-addr-transform
#       开启 AI Core 的地址转换。
#   -cce-aicore-dcci-insert-for-scalar=false
#       不让编译器自动为标量访问插入 DCCI(数据缓存维护)指令,由代码自己决定在哪里刷新缓存
#       (Kernel 里用的是显式的 DataCacheCleanAndInvalid)。
set(QUANT_MATMUL_ALL_TO_ALL_ASC_FLAGS
    "--npu-arch=dav-3510 -mllvm -cce-aicore-stack-size=0x8000 -mllvm -cce-aicore-function-stack-size=0x8000 -mllvm -cce-aicore-record-overflow=true -mllvm -cce-aicore-addr-transform -mllvm -cce-aicore-dcci-insert-for-scalar=false")
# add_sources 是 cmake/ascend/func.cmake 定义的宏:把编译器切换成 Bisheng,递归收集本目录下所有 .cpp,
# 并用上面的设备编译参数(再加上 -xasc,表示按 AscendC 源码处理)进行编译。
add_sources("${QUANT_MATMUL_ALL_TO_ALL_ASC_FLAGS}")
