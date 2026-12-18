# Copyright (c) 2026, Lu Lu

cmake_minimum_required(VERSION 3.20)
project(deepep_runtime LANGUAGES CXX)
if(CMAKE_CONFIGURATION_TYPES)
    message(FATAL_ERROR "Use a single-configuration generator such as Ninja or Unix Makefiles")
endif()
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()
file(WRITE "${CMAKE_BINARY_DIR}/compiler-info.json"
    "{\"id\":\"${CMAKE_CXX_COMPILER_ID}\",\"version\":\"${CMAKE_CXX_COMPILER_VERSION}\"}\n")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
option(DEEPEP_BUILD_EP_GMM_FUSED "Build Ascend950 communication/GMM experiment" OFF)
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
include(cmake/Dependencies.cmake)
find_package(Torch REQUIRED)
if(NOT IS_DIRECTORY "${TORCH_NPU_PATH}/include")
    message(FATAL_ERROR "Direct requires TORCH_NPU_PATH pointing to torch_npu")
endif()
find_library(DEEPEP_TORCH_NPU NAMES torch_npu PATHS "${TORCH_NPU_PATH}/lib" NO_DEFAULT_PATH REQUIRED)
option(DEEPEP_BUILD_MEGAMOE "Build Ascend950 MegaMoE" OFF)
option(DEEPEP_MEGAMOE_TIMER "Compile MegaMoE device tracing" OFF)
include(cmake/Device.cmake)
add_library(deepep_instances SHARED csrc/runtime/instances.cpp)
target_include_directories(deepep_instances PRIVATE "${ASCEND_HOME_PATH}/include" "${SHMEM_ROOT}/include")
target_link_libraries(deepep_instances PRIVATE shmem deepep_device ascendcl)
set_target_properties(deepep_instances PROPERTIES INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH FALSE)
install(TARGETS deepep_instances LIBRARY DESTINATION .)
pybind11_add_module(_C csrc/bindings/module.cpp csrc/runtime/session.cpp csrc/ops/notify.cpp csrc/ops/dispatch.cpp csrc/ops/combine.cpp csrc/ops/low_latency.cpp)
target_include_directories(_C PRIVATE csrc "${ASCEND_HOME_PATH}/include" "${SHMEM_ROOT}/include")
target_link_libraries(_C PRIVATE ascendcl shmem deepep_device deepep_instances ${CMAKE_DL_LIBS})
if(DEEPEP_DISPATCH_JIT)
    include(cmake/DispatchJit.cmake)
endif()
target_compile_options(_C PRIVATE "$<$<NOT:$<CONFIG:Debug>>:-O2>" -Wall -Wextra -Werror -fstack-protector-strong)
target_compile_options(_C PRIVATE "-ffile-prefix-map=${CMAKE_SOURCE_DIR}=."
    "-ffile-prefix-map=${SHMEM_ROOT}=SHMEM_SDK" "-ffile-prefix-map=${ASCEND_HOME_PATH}=CANN_SDK")
target_compile_definitions(_C PRIVATE "$<$<NOT:$<CONFIG:Debug>>:_FORTIFY_SOURCE=2>")
target_link_options(_C PRIVATE -Wl,-z,relro,-z,now,-z,noexecstack)
# SDKs are external dependencies. Never embed checkout/toolkit absolute RPATHs.
set_target_properties(_C PROPERTIES INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH FALSE)
install(TARGETS _C LIBRARY DESTINATION .)
include(cmake/Direct.cmake)
separate_arguments(_torch_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
# Torch's CXX_STANDARD is not inherited by targets that link against it.
get_target_property(_torch_standard torch CXX_STANDARD)
foreach(_module _C _clos_C)
    # Direct always includes Torch headers. Mesh needs them only for Dispatch JIT.
    if(_module STREQUAL "_clos_C" OR DEEPEP_DISPATCH_JIT)
        if(DEEPEP_DISPATCH_JIT)
            target_compile_features(${_module} PRIVATE cxx_std_20)
        endif()
        if(_torch_standard GREATER CMAKE_CXX_STANDARD)
            target_compile_features(${_module} PRIVATE cxx_std_${_torch_standard})
        endif()
        target_compile_options(${_module} PRIVATE ${_torch_flags})
        if(DEFINED DEEPEP_TORCH_CXX11_ABI)
            target_compile_definitions(${_module} PRIVATE _GLIBCXX_USE_CXX11_ABI=${DEEPEP_TORCH_CXX11_ABI})
        endif()
    endif()
    if(NOT DEEPEP_DISPATCH_JIT)
        target_compile_definitions(${_module} PRIVATE DEEPEP_DISPATCH_AOT=1)
    endif()
    if(_deepep_dynamic_meta)
        target_compile_definitions(${_module} PRIVATE DEEPEP_JIT_DYNAMIC_SHMEM=1)
    endif()
endforeach()
if(DEEPEP_BUILD_MEGAMOE)
    target_compile_definitions(_C PRIVATE DEEPEP_BUILD_MEGAMOE=1)
    target_include_directories(_C PRIVATE experiments/megamoe/csrc)
    target_sources(_C PRIVATE experiments/megamoe/csrc/runtime/megamoe_session.cpp)
    add_subdirectory(experiments/megamoe)
elseif(DEEPEP_MEGAMOE_TIMER)
    message(FATAL_ERROR "DEEPEP_MEGAMOE_TIMER requires MegaMoE")
endif()
if(DEEPEP_BUILD_EP_GMM_FUSED)
    target_compile_definitions(_C PRIVATE DEEPEP_BUILD_EP_GMM_FUSED=1)
    add_subdirectory(experiments/ep_gmm_fused)
endif()


# Capability declarations live alongside the targets actually built above.
# Packaging consumes this file instead of maintaining another operator list.
set(_capabilities [=[
{
  "capabilities": ["runtime-mte", "runtime-urma", "runtime-mpi-bootstrap", "runtime-shmem-huge1g-v1", "event", "elastic-notify-metadata-v7", "elastic-notify-profile-v1", "elastic-dispatch-expanded-v1", "elastic-combine-expanded-v3", "elastic-combine-rank-return-v1", "elastic-combine-return-slots-v2", "elastic-combine-chunk-tuning-v1", "elastic-combine-profile-v4", "elastic-combine-peers-v1", "elastic-combine-chunks-v2", "runtime-combine-sparse-qp-v1"],
  "communication_operations": ["ElasticBuffer.dispatch", "ElasticBuffer.combine"],
  "machine_backends": {
    "mesh_clos": {
      "module": "deep_ep._C", "device_library": "libdeepep_kernels.so",
      "device_jit": {"schema": 1, "scope": "dispatch", "source_root": "jit/kernels/dispatch"}
    },
    "mesh_pcie": {
      "module": "deep_ep._clos_C", "device_library": "libdeepep_clos_kernels.so",
      "device_jit": {"schema": 2, "scope": "dispatch", "source_root": "jit/direct"},
      "interfaces": ["Buffer", "ElasticBuffer"], "transport": "mte", "topk_index_bits": 64
    },
    "global_clos": {
      "module": "deep_ep._clos_C", "device_library": "libdeepep_clos_kernels.so",
      "device_jit": {"schema": 2, "scope": "dispatch", "source_root": "jit/direct"},
      "interfaces": ["Buffer", "ElasticBuffer"],
      "transport": "udma", "topk_index_bits": 64
    }
  }
}
]=])
if(NOT DEEPEP_DISPATCH_JIT)
    foreach(_backend mesh_clos mesh_pcie global_clos)
        string(JSON _capabilities REMOVE "${_capabilities}" machine_backends ${_backend} device_jit)
    endforeach()
endif()
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/capabilities.json" CONTENT "${_capabilities}")
