# Copyright (c) 2026, Lu Lu
# Modified by lishaoxun 2026

foreach(sdk ASCEND_HOME_PATH SHMEM_ROOT)
    if(NOT IS_DIRECTORY "${${sdk}}")
        message(FATAL_ERROR "${sdk} must identify an installed SDK")
    endif()
endforeach()
# Resolve from the selected SDK on every configure, including direct CMake use.
unset(ASCENDCL_LIBRARY CACHE)
unset(ASCEND_RUNTIME_LIBRARY CACHE)
unset(SHMEM_LIBRARY CACHE)
set(_cann_library_paths "${ASCEND_HOME_PATH}/lib64"
    "${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64")
find_library(ASCENDCL_LIBRARY NAMES ascendcl PATHS ${_cann_library_paths} NO_DEFAULT_PATH REQUIRED)
find_library(ASCEND_RUNTIME_LIBRARY NAMES runtime PATHS ${_cann_library_paths} NO_DEFAULT_PATH REQUIRED)
find_library(SHMEM_LIBRARY NAMES shmem PATHS "${SHMEM_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
add_library(ascendcl SHARED IMPORTED)
set_target_properties(ascendcl PROPERTIES IMPORTED_LOCATION "${ASCENDCL_LIBRARY}")
add_library(ascend_runtime SHARED IMPORTED)
set_target_properties(ascend_runtime PROPERTIES IMPORTED_LOCATION "${ASCEND_RUNTIME_LIBRARY}")
add_library(shmem SHARED IMPORTED)
set_target_properties(shmem PROPERTIES IMPORTED_LOCATION "${SHMEM_LIBRARY}")
include("${CMAKE_CURRENT_LIST_DIR}/ShmemDoorbell.cmake")

# Both Host bindings and Device libraries must use the installed SHMEM metadata ABI.
set(_shmem_mode_header "${SHMEM_ROOT}/include/host_device/shmem_common_macros.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_shmem_mode_header}")
file(STRINGS "${_shmem_mode_header}" _deepep_dynamic_meta REGEX "^#define ACLSHMEM_DYNAMIC_META 1$")
