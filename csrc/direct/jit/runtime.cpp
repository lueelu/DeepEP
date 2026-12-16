#include "jit/runtime.hpp"

#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "runtime/jit_config.hpp"

#include "common/launch.h"
#include "common/types.h"
#include "jit/abi.hpp"
#include "jit/spec.hpp"
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
#include "runtime/jit_preload.hpp"
#endif

namespace ascend_deepep::direct_jit {
namespace {

using deepep::jit::Runtime;
using Kernel = Runtime::Kernel;
std::mutex mutex;
std::unique_ptr<deep_jit::Config> configuration;

struct ContextState {
    std::shared_ptr<Runtime> runtime;
    std::map<Transport, std::shared_ptr<Kernel>> kernels;

    explicit ContextState(const deep_jit::Config& config)
        : runtime(deepep::jit::make_runtime(config, {"-DASCEND_DEEPEP_ARCH=3510", "-DEP_NUM_TOPK_IDX_BITS=64"}))
    {
#if DEEPEP_CLOS_DEBUG
        runtime->default_compiler_options.extra_bisheng_flags.push_back("-DDEEPEP_CLOS_DEBUG=1");
#endif
    }
};

// ACL contexts must remain alive while these handles are cached. In-process
// source/SDK reload and destroyed/recreated contexts are not supported.
std::map<aclrtContext, std::unique_ptr<ContextState>> contexts;

ContextState& current_state(bool create)
{
    if (!configuration) throw std::runtime_error("Direct JIT must be initialized before SHMEM construction");
    aclrtContext context = nullptr;
    DJ_ACL_CHECK(aclrtGetCurrentContext(&context));
    DJ_HOST_ASSERT(context != nullptr, "Direct JIT requires an active ACL context");
    auto found = contexts.find(context);
    if (found == contexts.end()) {
        if (!create) throw std::runtime_error("Direct JIT is not prepared in the current ACL context");
        auto state = std::make_unique<ContextState>(*configuration);
        found = contexts.emplace(context, std::move(state)).first;
    }
    return *found->second;
}

template <typename... Args>
void launch(Transport transport, uint32_t block_dim, void* stream, const Args&... args)
{
    if (block_dim == 0) throw std::invalid_argument("Direct JIT block_dim must be positive");
    std::shared_ptr<Runtime> runtime;
    std::shared_ptr<Kernel> kernel;
    {
        std::lock_guard lock(mutex);
        auto& state = current_state(false);
        const auto found = state.kernels.find(transport);
        if (found == state.kernels.end())
            throw std::runtime_error("Direct JIT kernel was not prepared before SHMEM construction");
        runtime = state.runtime;
        kernel = found->second;
    }
    // This path deliberately never compiles: one rank must not enter a
    // communication kernel while another rank is still preparing or failing.
    runtime->launch(kernel,
                    {.stream = static_cast<aclrtStream>(stream),
                     .num_blocks = block_dim,
                     .num_ubuf_bytes = descriptor(transport).ub_bytes},
                    args...);
}

template <typename T>
T tiling_value(const uint8_t* address)
{
    static_assert(std::is_trivially_copyable_v<T>);
    if (address == nullptr) throw std::invalid_argument("Direct JIT tiling_host must not be null");
    T value;
    std::memcpy(&value, address, sizeof(value));
    return value;
}

}  // namespace

void initialize(const std::string& library_root, const std::vector<std::string>& include_dirs,
                const std::string& signature)
{
    std::lock_guard lock(mutex);
    if (configuration) throw std::runtime_error("Direct JIT is already configured");
    configuration = deepep::jit::make_config(library_root, "EP_DIRECT", include_dirs, signature);
}

void prepare(const std::string& name)
{
    const auto transport = parse_transport(name);
    std::lock_guard lock(mutex);
    auto& state = current_state(true);
    if (state.kernels.contains(transport)) return;
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    // The SDK registers roots at dlopen and requires all modules before SHMEM initialization.
    deepep::PreloadLock preload_lock;
#endif
    const auto& item = descriptor(transport);
    auto kernel = state.runtime->compile(item.symbol, abi_source() + source(item));
    kernel->check_entry(item.symbol);
    state.kernels.emplace(transport, std::move(kernel));
}

void ensure_prepared(const std::string& name)
{
    const auto transport = parse_transport(name);
    std::lock_guard lock(mutex);
    if (!current_state(false).kernels.contains(transport))
        throw std::runtime_error("Prepare Direct JIT collectively before constructing a SHMEM Buffer");
}

}  // namespace ascend_deepep::direct_jit

using ascend_deepep::direct_jit::launch;
using ascend_deepep::direct_jit::tiling_value;
using ascend_deepep::direct_jit::Transport;

// The C ABI below is the existing Host launcher contract. Only submission
// changes; each tiling record is copied into the ACL argument buffer BY VALUE.

extern "C" ASCEND_DEEPEP_EXPORT void direct_dispatch_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* x, uint8_t* x_scales, uint8_t* topk_idx, uint8_t* topk_weights,
    uint8_t* num_tokens_per_rank, uint8_t* is_token_in_rank, uint8_t* num_tokens_per_expert, uint8_t* symmetric_buffer,
    uint8_t* recv_x, uint8_t* recv_x_scales, uint8_t* recv_topk_idx, uint8_t* recv_topk_weights,
    uint8_t* rank_prefix_matrix, uint8_t* channel_prefix_matrix, uint8_t* recv_channel_prefix_matrix,
    uint8_t* recv_src_idx, uint8_t* send_head, uint8_t* tiling_host, uint64_t ffts_addr)
{
    launch(Transport::Mte, block_dim, stream, x, x_scales, topk_idx, topk_weights, num_tokens_per_rank,
           is_token_in_rank, num_tokens_per_expert, symmetric_buffer, recv_x, recv_x_scales, recv_topk_idx,
           recv_topk_weights, rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx,
           send_head, tiling_value<ascend_deepep::DispatchTilingData>(tiling_host), ffts_addr);
}

extern "C" ASCEND_DEEPEP_EXPORT void direct_dispatch_udma_plan_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* x, uint8_t* x_scales, uint8_t* topk_idx, uint8_t* topk_weights,
    uint8_t* num_tokens_per_rank, uint8_t* is_token_in_rank, uint8_t* num_tokens_per_expert, uint8_t* symmetric_buffer,
    uint8_t* recv_x, uint8_t* recv_x_scales, uint8_t* recv_topk_idx, uint8_t* recv_topk_weights,
    uint8_t* rank_prefix_matrix, uint8_t* channel_prefix_matrix, uint8_t* recv_channel_prefix_matrix,
    uint8_t* recv_src_idx, uint8_t* send_head, uint8_t* dispatch_plan, uint8_t* tiling_host, uint64_t ffts_addr)
{
    launch(Transport::Udma, block_dim, stream, x, x_scales, topk_idx, topk_weights, num_tokens_per_rank,
           is_token_in_rank, num_tokens_per_expert, symmetric_buffer, recv_x, recv_x_scales, recv_topk_idx,
           recv_topk_weights, rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx,
           send_head, dispatch_plan, tiling_value<ascend_deepep::DispatchTilingData>(tiling_host), ffts_addr);
}
