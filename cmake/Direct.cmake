# Direct uses Torch for both AOT and JIT.
find_library(_torch_python NAMES torch_python PATHS "${TORCH_INSTALL_PREFIX}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(_tiling NAMES tiling_api PATHS "${ASCEND_HOME_PATH}/lib64" REQUIRED)
find_library(_platform NAMES platform PATHS "${ASCEND_HOME_PATH}/lib64" REQUIRED)

set(_direct_root "${CMAKE_SOURCE_DIR}/csrc/direct")
pybind11_add_module(_clos_C NO_EXTRAS
    "${_direct_root}/bindings/pybind.cpp" "${_direct_root}/bindings/torch_classes.cpp"
    "${_direct_root}/ops/launcher.cpp" "${_direct_root}/runtime/shmem_instance.cpp"
    "${_direct_root}/runtime/buffer_runtime.cpp" "${_direct_root}/runtime/kernel_trace.cpp"
    "${_direct_root}/ops/unpermute.cpp" "${_direct_root}/ops/combine.cpp"
    "${_direct_root}/ops/dispatch.cpp" "${_direct_root}/ops/permute.cpp")

target_include_directories(_clos_C PRIVATE "${_direct_root}" "${CMAKE_SOURCE_DIR}/csrc"
    ${TORCH_INCLUDE_DIRS} "${TORCH_NPU_PATH}/include" "${TORCH_NPU_PATH}/.."
    "${TORCH_NPU_PATH}/include/third_party/acl/inc"
    "${ASCEND_HOME_PATH}/include" "${ASCEND_HOME_PATH}/include/experiment/runtime"
    "${SHMEM_ROOT}/include" "${SHMEM_ROOT}/src")
if(DEEPEP_DISPATCH_JIT)
    # Keep the Host tiling ABI tied to the exact header installed for Device JIT.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_direct_root}/common/types.h")
    file(SHA256 "${_direct_root}/common/types.h" _direct_types_sha256)
    target_compile_definitions(_clos_C PRIVATE DEEPEP_DIRECT_TYPES_SHA256="${_direct_types_sha256}")
    target_sources(_clos_C PRIVATE "${_direct_root}/jit/runtime.cpp")
    deepep_apply_dispatch_jit(_clos_C "${_direct_root}/jit/runtime.cpp")
    set_property(SOURCE "${_direct_root}/jit/runtime.cpp" APPEND PROPERTY COMPILE_DEFINITIONS
        DEEPEP_CLOS_DEBUG=$<BOOL:${DEEPEP_CLOS_DEBUG}>)
endif()
target_compile_definitions(_clos_C PRIVATE TORCH_EXTENSION_NAME=_clos_C
    ASCEND_DEEPEP_ARCH=3510 EP_NUM_TOPK_IDX_BITS=64)
target_compile_options(_clos_C PRIVATE -O2)
target_link_libraries(_clos_C PRIVATE ${TORCH_LIBRARIES} "${_torch_python}" "${DEEPEP_TORCH_NPU}"
    ascendcl ascend_runtime shmem deepep_clos_device deepep_instances "${_tiling}" "${_platform}" ${CMAKE_DL_LIBS})
set_target_properties(_clos_C PROPERTIES INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH FALSE)
install(TARGETS _clos_C LIBRARY DESTINATION .)
