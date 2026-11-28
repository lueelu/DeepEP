# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

# MegaMoE is an optional Torch-bound extension. The core _C keeps its original ABI.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Headers.cmake")
ascend_deepep_find_mega_moe_headers()
find_program(BISHENG bisheng PATHS "${ASCEND_HOME_PATH}/tools/bisheng_compiler/bin" NO_DEFAULT_PATH REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -c
    "import torch,torch_npu; from pathlib import Path; print(torch.utils.cmake_prefix_path); print(Path(torch_npu.__file__).parent)"
    OUTPUT_VARIABLE framework_paths OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" framework_paths "${framework_paths}")
list(GET framework_paths 0 torch_cmake)
list(GET framework_paths 1 torch_npu_root)
list(APPEND CMAKE_PREFIX_PATH "${torch_cmake}")
find_package(Torch REQUIRED)
find_library(TORCH_NPU_LIBRARY torch_npu PATHS "${torch_npu_root}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(TORCH_PYTHON_LIBRARY torch_python PATHS "${TORCH_INSTALL_PREFIX}/lib" NO_DEFAULT_PATH REQUIRED)

set(beta_include
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe"
    "${CATLASS_ROOT}/include" "${CATLASS_ROOT}/examples/common"
    "${SHMEM_ROOT}/include" "${SHMEM_ROOT}/src" "${SHMEM_ROOT}/src/device"
    "${ASCEND_HOME_PATH}/include" "${ASCEND_HOME_PATH}/pkg_inc"
    "${ASCEND_HOME_PATH}/include/experiment/runtime"
    "${ASCEND_HOME_PATH}/pkg_inc/runtime"
    "${ASCEND_HOME_PATH}/include/op_common"
    "${ASCEND_HOME_PATH}/pkg_inc/op_common"
    "${ASCEND_HOME_PATH}/compiler/ascendc/act"
    "${ASCEND_HOME_PATH}/aarch64-linux/asc/atcos"
    "${ASCEND_DEEPEP_MEGA_MOE_COMMON_INCLUDE_DIR}"
    "${ASCEND_DEEPEP_MEGA_MOE_COMMON_INCLUDE_DIR}/tensor_api"
    "${ASCEND_DEEPEP_MEGA_MOE_COMMON_INCLUDE_DIR}/tensor_api/include")
set(kernel_flags
    -O2 -std=c++17 -xasc --npu-arch=dav-3510 --cce-auto-infer-kernel-type=false
    --cce-auto-sync=off --cce-fatobj-link -shared -fPIC -Wl,-soname,libmegamoe_kernel.so
    -DCATLASS_ARCH=3510 -DASCEND_DEEPEP_DIRECT_TENSOR_INPUT=1
    -DASCEND_DEEPEP_DISABLE_MEGA_MOE_EXCEPTION_DUMP=1 -DENABLE_TENSOR_API
    -DNOT_DYNAMIC_COMPILE -DHIGH_PERFORMANCE=1 -DDETERMINISTIC_MODE=0 -DL2_CACHE_HINT)
if(DEEPEP_MEGAMOE_TIMER)
    list(APPEND kernel_flags -DDEEPEP_MEGAMOE_TIMER=1)
endif()
foreach(path IN LISTS beta_include)
    list(APPEND kernel_flags "-I${path}")
endforeach()
find_file(api_header ascendc_api_version.h
    PATHS "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/lib"
          "${ASCEND_HOME_PATH}/aarch64-linux/tikcpp/tikcfw/lib" NO_DEFAULT_PATH)
if(api_header)
    file(STRINGS "${api_header}" api_version REGEX "^#define ASCENDC_API_VERSION [0-9]+")
    string(REGEX REPLACE ".*ASCENDC_API_VERSION ([0-9]+).*" "\\1" api_version "${api_version}")
    list(APPEND kernel_flags "-DASCENDC_API_VERSION=${api_version}")
endif()
set(kernel_library "${CMAKE_CURRENT_BINARY_DIR}/libmegamoe_kernel.so")
file(GLOB_RECURSE kernel_headers CONFIGURE_DEPENDS "csrc/kernels/*.hpp")
add_custom_command(OUTPUT "${kernel_library}"
    COMMAND "${BISHENG}" ${kernel_flags} csrc/kernels/mega_moe/mega_moe.cpp
        "-L${ASCEND_HOME_PATH}/lib64" "-L${SHMEM_ROOT}/lib"
        -lruntime -lascendcl -lshmem -lgraph_base -ltiling_api -lplatform -lregister -ldl -lstdc++ -lm
        -o "${kernel_library}"
    DEPENDS csrc/kernels/mega_moe/mega_moe.cpp csrc/kernel_launch.hpp ${kernel_headers}
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" VERBATIM)
set(urma_kernel_library "${CMAKE_CURRENT_BINARY_DIR}/libmegamoe_urma_kernel.so")
set(urma_kernel_flags ${kernel_flags})
list(PREPEND urma_kernel_flags "-I${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe_urma")
list(APPEND urma_kernel_flags -fvisibility=hidden -DDEEPEP_MEGAMOE_URMA=1)
list(REMOVE_ITEM urma_kernel_flags -Wl,-soname,libmegamoe_kernel.so)
list(APPEND urma_kernel_flags -Wl,-soname,libmegamoe_urma_kernel.so)
add_custom_command(OUTPUT "${urma_kernel_library}"
    COMMAND "${BISHENG}" ${urma_kernel_flags} csrc/kernels/mega_moe_urma/mega_moe_urma.cpp
        "-L${ASCEND_HOME_PATH}/lib64" "-L${SHMEM_ROOT}/lib"
        -lruntime -lascendcl -lshmem -lgraph_base -ltiling_api -lplatform -lregister -ldl -lstdc++ -lm
        -o "${urma_kernel_library}"
    DEPENDS csrc/kernels/mega_moe_urma/mega_moe_urma.cpp ${kernel_headers}
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" VERBATIM)
add_custom_target(megamoe_device DEPENDS "${kernel_library}" "${urma_kernel_library}")
pybind11_add_module(megamoe_ext csrc/bindings.cpp csrc/forward.cpp csrc/kernel_launch.cpp)
set_target_properties(megamoe_ext PROPERTIES OUTPUT_NAME _C
    INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH FALSE)
target_include_directories(megamoe_ext PRIVATE ${beta_include} ${TORCH_INCLUDE_DIRS} "${torch_npu_root}/include")
separate_arguments(torch_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(megamoe_ext PRIVATE ${torch_flags} -O2 -fstack-protector-strong)
target_compile_definitions(megamoe_ext PRIVATE CATLASS_ARCH=3510)
if(DEEPEP_MEGAMOE_TIMER)
    target_compile_definitions(megamoe_ext PRIVATE DEEPEP_MEGAMOE_TIMER=1)
endif()
add_library(megamoe_kernel SHARED IMPORTED)
add_library(megamoe_urma_kernel SHARED IMPORTED)
set_target_properties(megamoe_urma_kernel PROPERTIES IMPORTED_LOCATION "${urma_kernel_library}")
set_target_properties(megamoe_kernel PROPERTIES IMPORTED_LOCATION "${kernel_library}")
add_dependencies(megamoe_ext megamoe_device)
target_link_libraries(megamoe_ext PRIVATE ${TORCH_LIBRARIES} "${TORCH_PYTHON_LIBRARY}"
    "${TORCH_NPU_LIBRARY}" megamoe_kernel megamoe_urma_kernel shmem ascendcl)
target_link_directories(megamoe_ext PRIVATE "${ASCEND_HOME_PATH}/lib64")
target_link_libraries(megamoe_ext PRIVATE platform tiling_api)
target_link_options(megamoe_ext PRIVATE -Wl,-z,relro,-z,now,-z,noexecstack)
install(TARGETS megamoe_ext LIBRARY DESTINATION ../deep_ep_experimental/megamoe)
install(FILES "${kernel_library}" DESTINATION ../deep_ep_experimental/megamoe)
install(FILES "${urma_kernel_library}" DESTINATION ../deep_ep_experimental/megamoe)

# Build the same compute headers for the two plan ABIs. Only the EP32 host
# and device targets select the RoCE transport and its symmetric window layout.
set(ep32_include "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/csrc_ep32" "${CMAKE_CURRENT_SOURCE_DIR}/csrc_ep32/kernels/mega_moe")
set(ep32_flags ${kernel_flags})
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Ep32Sgid.cmake")
list(REMOVE_ITEM ep32_flags -Wl,-soname,libmegamoe_kernel.so)
list(PREPEND ep32_flags "-I${CMAKE_CURRENT_SOURCE_DIR}" "-I${CMAKE_CURRENT_SOURCE_DIR}/csrc_ep32" "-I${CMAKE_CURRENT_SOURCE_DIR}/csrc_ep32/kernels/mega_moe")
list(APPEND ep32_flags -Wl,-Bsymbolic-functions -Wl,-soname,libmegamoe_ep32_kernel.so -DDEEPEP_MEGAMOE_ROCE=1
    -DACLSHMEMI_RDMA_K_BACKEND_HNS_1825=1 "-DACLSHMEMI_HNS_1825_PI_ON_CHIP=${DEEPEP_SHMEM_HNS_1825_PI_ON_CHIP}")
set(ep32_library "${CMAKE_CURRENT_BINARY_DIR}/libmegamoe_ep32_kernel.so")
file(GLOB_RECURSE ep32_headers CONFIGURE_DEPENDS "csrc_ep32/kernels/*.hpp")
add_custom_command(OUTPUT "${ep32_library}"
    COMMAND "${BISHENG}" ${ep32_flags} csrc_ep32/kernels/mega_moe/mega_moe.cpp
        "-L${ASCEND_HOME_PATH}/lib64" "-L${SHMEM_ROOT}/lib"
        -lruntime -lascendcl -lshmem -lgraph_base -ltiling_api -lplatform -lregister -ldl -lstdc++ -lm
        -o "${ep32_library}"
    DEPENDS csrc_ep32/kernels/mega_moe/mega_moe.cpp csrc_ep32/kernel_launch.hpp ${ep32_headers} ${kernel_headers} ${ep32_sgid_header}
        "${PROJECT_SOURCE_DIR}/csrc/common/megamoe_combine_config.hpp"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" VERBATIM)
add_custom_target(megamoe_ep32_device DEPENDS "${ep32_library}")
set(fp4_check_flags ${ep32_flags})
list(REMOVE_ITEM fp4_check_flags -shared -Wl,-soname,libmegamoe_ep32_kernel.so)
add_custom_target(megamoe_check_fp4_l1
    COMMAND "${BISHENG}" ${fp4_check_flags} tests/check_fp4_l1.cpp "-L${ASCEND_HOME_PATH}/lib64"
        -lruntime -lascendcl -lstdc++ -lm -o "${CMAKE_CURRENT_BINARY_DIR}/check_fp4_l1"
    COMMAND "${CMAKE_CURRENT_BINARY_DIR}/check_fp4_l1"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" VERBATIM)
pybind11_add_module(megamoe_ep32_ext csrc_ep32/bindings.cpp csrc_ep32/forward.cpp)
set_target_properties(megamoe_ep32_ext PROPERTIES OUTPUT_NAME _ep32_C
    INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH FALSE)
target_include_directories(megamoe_ep32_ext PRIVATE ${ep32_include} ${beta_include} ${TORCH_INCLUDE_DIRS} "${torch_npu_root}/include"
    "${PROJECT_SOURCE_DIR}/csrc")
target_compile_options(megamoe_ep32_ext PRIVATE ${torch_flags} -O2 -fstack-protector-strong)
target_compile_definitions(megamoe_ep32_ext PRIVATE CATLASS_ARCH=3510 DEEPEP_MEGAMOE_ROCE=1
    ACLSHMEMI_RDMA_K_BACKEND_HNS_1825=1 ACLSHMEMI_HNS_1825_PI_ON_CHIP=${DEEPEP_SHMEM_HNS_1825_PI_ON_CHIP})
if(DEEPEP_MEGAMOE_TIMER)
    target_compile_definitions(megamoe_ep32_ext PRIVATE DEEPEP_MEGAMOE_TIMER=1)
endif()
add_library(megamoe_ep32_kernel SHARED IMPORTED)
set_target_properties(megamoe_ep32_kernel PROPERTIES IMPORTED_LOCATION "${ep32_library}")
add_dependencies(megamoe_ep32_ext megamoe_ep32_device)
target_link_libraries(megamoe_ep32_ext PRIVATE ${TORCH_LIBRARIES} "${TORCH_PYTHON_LIBRARY}"
    "${TORCH_NPU_LIBRARY}" megamoe_ep32_kernel shmem ascendcl)
target_link_directories(megamoe_ep32_ext PRIVATE "${ASCEND_HOME_PATH}/lib64")
target_link_libraries(megamoe_ep32_ext PRIVATE platform tiling_api)
target_link_options(megamoe_ep32_ext PRIVATE -Wl,-z,relro,-z,now,-z,noexecstack)
install(TARGETS megamoe_ep32_ext LIBRARY DESTINATION ../deep_ep_experimental/megamoe)
install(FILES "${ep32_library}" DESTINATION ../deep_ep_experimental/megamoe)
