# Dispatch payloads are compiled for the selected topology. Other kernels retain their AOT build.
find_package(Torch REQUIRED)
if(NOT IS_DIRECTORY "${TORCH_NPU_PATH}/include")
    message(FATAL_ERROR "Dispatch JIT requires TORCH_NPU_PATH pointing to torch_npu")
endif()
find_library(DEEPEP_TORCH_NPU NAMES torch_npu PATHS "${TORCH_NPU_PATH}/lib" NO_DEFAULT_PATH REQUIRED)
include("${CMAKE_CURRENT_LIST_DIR}/DeepJIT.cmake")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${DEEPEP_DEEPJIT_HEADERS})

# Include the Dispatch adapter in the runtime cache key without modifying DeepJIT.
file(GLOB_RECURSE _dispatch_headers RELATIVE "${CMAKE_SOURCE_DIR}" CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/csrc/runtime/dispatch_jit/*.hpp")
list(APPEND _dispatch_headers "csrc/runtime/jit_config.hpp")
list(SORT _dispatch_headers)
set(_dispatch_identity "")
foreach(_relative IN LISTS _dispatch_headers)
    set(_path "${CMAKE_SOURCE_DIR}/${_relative}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_path}")
    file(SHA256 "${_path}" _sha)
    string(APPEND _dispatch_identity "${_relative}:${_sha}\n")
endforeach()
string(SHA256 _dispatch_adapter_id "${_dispatch_identity}")

separate_arguments(_torch_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
set(_shmem_mode_header "${SHMEM_ROOT}/include/host_device/shmem_common_macros.h")
if(EXISTS "${_shmem_mode_header}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_shmem_mode_header}")
    file(STRINGS "${_shmem_mode_header}" _jit_dynamic_meta REGEX "^#define ACLSHMEM_DYNAMIC_META 1$")
endif()

function(deepep_apply_dispatch_jit target)
    deepep_apply_deepjit(${target})
    set_target_properties(${target} PROPERTIES CXX_STANDARD 20)
    target_compile_options(${target} PRIVATE ${_torch_flags})
    if(DEFINED DEEPEP_TORCH_CXX11_ABI)
        target_compile_definitions(${target} PRIVATE _GLIBCXX_USE_CXX11_ABI=${DEEPEP_TORCH_CXX11_ABI})
    endif()
    if(_jit_dynamic_meta)
        target_compile_definitions(${target} PRIVATE DEEPEP_JIT_DYNAMIC_SHMEM=1)
    endif()
    # Keep the ACL bindings private to Dispatch. MegaMoE uses DeepJIT's lazy driver.
    target_compile_definitions(${target} PRIVATE deep_jit=deepep_dispatch_deepjit)
    # Only translation units that include DeepJIT depend on the adapter signature.
    set_property(SOURCE ${ARGN} APPEND PROPERTY COMPILE_DEFINITIONS
        DEEPEP_DISPATCH_DEEPJIT_SIGNATURE="${DEEPEP_DEEPJIT_SIGNATURE}:${_dispatch_adapter_id}")
    set_property(SOURCE ${ARGN} APPEND PROPERTY COMPILE_OPTIONS -Wno-missing-field-initializers
        -Wno-attributes -Wno-deprecated-declarations -Wno-unused-function)
endfunction()

target_include_directories(_C SYSTEM PRIVATE ${TORCH_INCLUDE_DIRS}
    "${TORCH_NPU_PATH}/include" "${TORCH_NPU_PATH}/include/third_party/acl/inc")
deepep_apply_dispatch_jit(_C csrc/bindings/module.cpp csrc/ops/dispatch.cpp csrc/ops/low_latency.cpp)
target_link_libraries(_C PRIVATE ${TORCH_LIBRARIES} "${DEEPEP_TORCH_NPU}")
# Only the device sources reachable from the Dispatch entries belong in the wheel.
set(_jit_manifest "${CMAKE_CURRENT_LIST_DIR}/DispatchJitSources.txt")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_jit_manifest}")
file(STRINGS "${_jit_manifest}" _jit_sources)
foreach(_source IN LISTS _jit_sources)
    get_filename_component(_subdir "${_source}" DIRECTORY)
    install(FILES "${CMAKE_SOURCE_DIR}/csrc/${_source}" DESTINATION "jit/${_subdir}")
endforeach()
install(FILES "${CMAKE_SOURCE_DIR}/third-party/deepseek-deepjit.LICENSE" DESTINATION jit RENAME DeepJIT.LICENSE)
