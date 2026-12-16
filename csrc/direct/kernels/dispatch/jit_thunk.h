#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

// A dynamic-metadata SHMEM module is compiled with its usual Bisheng host
// launcher so the SDK registers this module's metadata root. DeepJIT passes
// pointers to the actual argument values. Only the penultimate argument needs
// adaptation: kernels take tiling by value, their host wrappers take its address.
namespace ascend_deepep::direct_jit {
template <typename T, bool IsTiling>
inline T shared_arg(void* slot)
{
    if constexpr (IsTiling) {
        static_assert(std::is_same_v<T, uint8_t*>);
        return static_cast<uint8_t*>(slot);
    } else {
        return *static_cast<T*>(slot);
    }
}

template <typename... Args, std::size_t... I>
inline void launch_shared(void (*wrapper)(uint32_t, void*, Args...), uint32_t blocks, void* stream,
                          void* const* values, std::index_sequence<I...>)
{
    wrapper(blocks, stream, shared_arg<Args, I + 2 == sizeof...(Args)>(values[I])...);
}

template <typename... Args>
inline void launch_shared(void (*wrapper)(uint32_t, void*, Args...), uint32_t blocks, void* stream, void* const* values)
{
    launch_shared(wrapper, blocks, stream, values, std::index_sequence_for<Args...>{});
}
}  // namespace ascend_deepep::direct_jit

#define DEEPEP_DIRECT_EXPORT_JIT_THUNK(kernel_name, wrapper)                                                \
    extern "C" ASCEND_DEEPEP_EXPORT const char* deepep_jit_entry_name() { return #kernel_name; }            \
    extern "C" ASCEND_DEEPEP_EXPORT void deepep_jit_launch_##kernel_name(uint32_t blocks, void* stream,    \
                                                                        void* const* values)                \
    {                                                                                                       \
        ascend_deepep::direct_jit::launch_shared(wrapper, blocks, stream, values);                          \
    }
