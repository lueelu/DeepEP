// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "forward.hpp"
#include "arena.hpp"
#include "kernel_launch.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

#include <acl/acl.h>
#include "shmem.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "tiling/platform/platform_ascendc.h"

#include "csrc/check.hpp"
#include "kernels/mega_moe_common/common/ascend_timer_v2.hpp"
#include "kernels/mega_moe_common/common/mega_moe_constants.hpp"
#include "kernels/mega_moe_common/common/mega_moe_workspace.hpp"
#include "kernels/mega_moe_common/mc2_common/mc2_moe_context.hpp"

namespace deepep::megamoe_ep32 {
namespace {

// Raw launches allocate the kernel-visible WorkspaceInfo regions,
// the AscendC system workspace, and a 50 MiB reserve.
constexpr int64_t kReservedWorkspaceBytes = 50LL * 1024LL * 1024LL;

template <typename T>
T CeilDiv(T value, T divisor)
{
    return (value + divisor - 1) / divisor;
}

template <typename T>
T AlignUp(T value, T alignment)
{
    return CeilDiv(value, alignment) * alignment;
}

uint32_t DispatchCopyBytes(const MegaMoeTilingData& t)
{
    const uint32_t token = AlignUp(t.h, uint32_t{256});
    const uint32_t scale = AlignUp(CeilDiv(t.h, uint32_t{32}), uint32_t{32});
    return MegaMoeImpl::UseHierarchicalRoce(&t) ? MegaMoeImpl::DispatchPacketCount(token + scale) * 480U
                                                : token + scale;
}

MegaMoeDispatchBufferConfig DispatchConfig(const MegaMoeTilingData& t, uint32_t ub)
{
    MegaMoeDispatchBufferConfig c{};
    // Compact-route receive stores at most one local-expert index per source
    // token.  The old mask route used numMaxTokens * topK here.
    const uint64_t total = static_cast<uint64_t>(t.numMaxTokensPerRank);
    const uint64_t aligned = AlignUp(total, uint64_t{256});
    c.copyBufferBytes = DispatchCopyBytes(t);
    const uint32_t fixed =
        AlignUp(t.epWorldSize * t.moeExpertPerRank * 4U, 32U) + AlignUp(t.moeExpertPerRank * 4U, 32U);
    const uint32_t slotBytes = c.copyBufferBytes + 32U;
    uint32_t items = static_cast<uint32_t>(std::min<uint64_t>(aligned, BASE_RECV_ROUTE_ITEMS_PER_BATCH));
    if (MegaMoeImpl::UseHierarchicalRoce(&t)) {
        // Each source contributes at most bs indices per expert. Every segment starts on a 32-byte block.
        constexpr uint32_t blockItems = 32U / sizeof(int32_t);
        const uint32_t allSources = MegaMoeImpl::HIERARCHICAL_RANKS_PER_HOST * AlignUp(t.bs, blockItems);
        const uint32_t minimum = fixed + MIN_DISPATCH_BUFFER_COUNT * slotBytes;
        TORCH_CHECK(ub >= minimum + 32U, "Not enough Dispatch UB for a token, metadata and an index window");
        const uint32_t available = (ub - minimum) / 32U * blockItems;
        items = std::min(std::max(items, allSources), available);
    }
    const uint32_t withoutSlots = fixed + items * sizeof(int32_t);
    const uint32_t budget = ub > withoutSlots ? ub - withoutSlots : 0U;
    c.bufferCount =
        std::clamp(static_cast<int32_t>(budget / slotBytes), MIN_DISPATCH_BUFFER_COUNT, MAX_DISPATCH_BUFFER_COUNT);
    if (items < total) {
        const uint32_t fixedWithSlots = fixed + c.bufferCount * slotBytes;
        const uint32_t routeBudget = ub > fixedWithSlots ? ub - fixedWithSlots : 0U;
        const uint32_t expanded = (routeBudget / sizeof(int32_t)) / 256U * 256U;
        items = std::max(items, static_cast<uint32_t>(std::min<uint64_t>(expanded, aligned)));
    }
    c.routeItemsPerBatch = static_cast<int32_t>(items);
    c.routeBatchCount = static_cast<int32_t>(CeilDiv(total, static_cast<uint64_t>(items)));
    return c;
}

MegaMoeSendMaskBufferConfig SendMaskConfig(const MegaMoeTilingData& t, uint32_t fixed, uint32_t owned_experts,
                                           uint32_t ub)
{
    MegaMoeSendMaskBufferConfig c{};
    const uint64_t total = static_cast<uint64_t>(t.numMaxTokensPerRank) * t.topK;
    const bool rail = MegaMoeImpl::UseDecodeRailRouting(&t);
    const uint64_t storage =
        rail ? CeilDiv<uint64_t>(total, MegaMoeImpl::RAIL_PACKET_DATA_WORDS) * MegaMoeImpl::RAIL_PACKET_WORDS : total;
    const uint64_t aligned = AlignUp(storage, uint64_t{256});
    const auto payload_capacity = [rail](uint64_t slots) {
        return rail ? slots / MegaMoeImpl::RAIL_PACKET_WORDS * MegaMoeImpl::RAIL_PACKET_DATA_WORDS : slots;
    };
    c.routeItemsPerBatch = static_cast<int32_t>(std::min<uint64_t>(aligned, BASE_SEND_ROUTE_ITEMS_PER_BATCH));
    c.routeBatchCount = static_cast<int32_t>(CeilDiv(total, payload_capacity(c.routeItemsPerBatch)));
    auto route_slot_bytes = [&](uint32_t route_items) {
        // A batch can begin in the middle of a token's top-k segment.  Reserve
        // one matched index per covered token, including both boundary tokens.
        const uint64_t matched = CeilDiv<uint64_t>(static_cast<uint64_t>(route_items) + t.topK - 1U, t.topK);
        const uint64_t valid_index_bytes = AlignUp<uint64_t>(matched * sizeof(int32_t), 32U);
        return static_cast<uint32_t>(route_items / 8U + valid_index_bytes);
    };
    c.bufferBytes = route_slot_bytes(static_cast<uint32_t>(c.routeItemsPerBatch));
    const uint32_t route_bytes = static_cast<uint32_t>(c.routeItemsPerBatch) * 4U;
    const uint32_t without_masks = fixed + 2U * route_bytes;
    const uint32_t budget = ub > without_masks ? ub - without_masks : 0U;
    c.bufferCount = std::min(static_cast<int32_t>(budget / c.bufferBytes), MAX_SEND_MASK_BUFFER_COUNT);
    const uint64_t pushes = static_cast<uint64_t>(c.routeBatchCount) * owned_experts;
    if (pushes > 0 && static_cast<uint64_t>(c.bufferCount) > pushes) {
        c.bufferCount = static_cast<int32_t>(pushes);
    }
    c.bufferCount = std::max(c.bufferCount, MIN_SEND_MASK_BUFFER_COUNT);
    if (payload_capacity(c.routeItemsPerBatch) < total) {
        const uint64_t fixed_with_padding =
            static_cast<uint64_t>(fixed) + static_cast<uint64_t>(c.bufferCount) * (32U + 2U * sizeof(int32_t));
        const uint64_t route_budget = ub > fixed_with_padding ? ub - fixed_with_padding : 0U;
        const uint64_t ring_bits =
            static_cast<uint64_t>(c.bufferCount) +
            CeilDiv<uint64_t>(static_cast<uint64_t>(c.bufferCount) * sizeof(int32_t) * 8U, t.topK);
        uint64_t expanded = route_budget * 8U / (2U * sizeof(int32_t) * 8U + ring_bits);
        expanded = expanded / 256U * 256U;
        expanded = std::min<uint64_t>(expanded, aligned);
        if (expanded > static_cast<uint64_t>(c.routeItemsPerBatch)) {
            c.routeItemsPerBatch = static_cast<int32_t>(expanded);
            c.routeBatchCount = static_cast<int32_t>(CeilDiv(total, payload_capacity(expanded)));
            c.bufferBytes = route_slot_bytes(static_cast<uint32_t>(expanded));
        }
    }
    if (MegaMoeImpl::UseRouteAllGather(&t)) {
        const uint32_t words =
            CeilDiv(t.bs * t.topK, MegaMoeImpl::RAIL_PACKET_DATA_WORDS) * MegaMoeImpl::RAIL_PACKET_WORDS;
        c.routeItemsPerBatch = static_cast<int32_t>(AlignUp(words, 256U));
        c.routeBatchCount = 1;
        c.bufferCount = MIN_SEND_MASK_BUFFER_COUNT;
        const uint32_t indices = AlignUp(t.bs, 32U) * t.moeExpertPerRank * sizeof(int32_t);
        c.bufferBytes = std::max(route_slot_bytes(c.routeItemsPerBatch),
                                 AlignUp(CeilDiv(indices, static_cast<uint32_t>(c.bufferCount)), 32U));
        TORCH_CHECK(
            fixed + 2ULL * c.routeItemsPerBatch * 4U + static_cast<uint64_t>(c.bufferCount) * c.bufferBytes <= ub,
            "Insufficient UB for gathered routes");
    }
    return c;
}

void SetSendMaskConfigs(MegaMoeTilingData& t, uint32_t ub)
{
    const auto flags = MegaMoeImpl::WorkspaceInfo(nullptr, &t).flagResetElementCount;
    const uint32_t reset_per_core = static_cast<uint32_t>(CeilDiv<int64_t>(flags, t.blockAivNum));
    const uint32_t reset_count = std::min(reset_per_core, static_cast<uint32_t>(DISPATCH_RESET_BATCH));
    const uint32_t reset_bytes = AlignUp(reset_count, uint32_t{MegaMoeImpl::INT32_PER_256B}) * 4U;
    const uint32_t quant_out = AlignUp(t.h, 256U) + AlignUp(CeilDiv(t.h, 32U), 32U);
    const uint32_t quant_in = AlignUp(t.h, 128U) * 2U;
    const auto sharedPolicy = MegaMoeImpl::SelectSharedExpertPolicy(
        t.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4, t.sharedExpertNum, t.bs);
    const uint32_t route_cores = sharedPolicy.routeAiv1Only ? t.aicNum : t.blockAivNum;
    const uint32_t max_experts = MegaMoeImpl::CalcSendMaskExpertCapacity(&t, route_cores);
    const uint32_t accumulator = AlignUp(max_experts * 4U, 32U);
    const uint32_t fixed = reset_bytes + 2048U + 2U * quant_out + 2U * quant_in + accumulator;
    const uint32_t experts = t.epWorldSize * t.moeExpertPerRank;
    const uint32_t base = experts / route_cores;
    t.sendMaskCoreCountWithExtraExpert = experts % route_cores;
    const bool rail = MegaMoeImpl::UseDecodeRailRouting(&t);
    t.sendMaskConfigForCoreWithExtraExpert = SendMaskConfig(t, fixed, rail ? max_experts : base + 1U, ub);
    t.sendMaskConfigForCoreWithoutExtraExpert = SendMaskConfig(t, fixed, rail ? max_experts : base, ub);
}

MegaMoeUnpermuteBufferConfig UnpermuteConfig(const MegaMoeTilingData& t, uint32_t core_tokens, uint32_t ub)
{
    MegaMoeUnpermuteBufferConfig c{};
    if (core_tokens == 0) return c;
    const uint32_t bf16_bytes = AlignUp(t.h * 2U, 32U);
    const uint32_t fp32_bytes = AlignUp(t.h * 4U, 32U);
    const uint32_t slot_bytes = bf16_bytes + fp32_bytes;
    c.bf16SlotElementCount = bf16_bytes / 2U;
    c.fp32SlotElementCount = fp32_bytes / 4U;
    const uint32_t base_tokens = UNPERMUTE_WEIGHT_ITEMS_PER_BATCH / t.topK;
    c.tokensPerBatch = static_cast<int32_t>(std::min(base_tokens, core_tokens));
    auto set_weight_bytes = [&]() {
        c.topKWeightsBufferBytes = AlignUp(static_cast<uint32_t>(c.tokensPerBatch) * t.topK * 4U, 32U);
        c.topKWeightsConversionBufferBytes = 0U;
    };
    set_weight_bytes();
    const uint32_t before_inputs = c.topKWeightsBufferBytes + slot_bytes;
    const uint32_t input_budget = ub > before_inputs ? ub - before_inputs : 0U;
    c.inputBufferCount = std::clamp(static_cast<int32_t>(input_budget / slot_bytes), MIN_UNPERMUTE_INPUT_BUFFER_COUNT,
                                    MAX_UNPERMUTE_INPUT_BUFFER_COUNT);
    c.inputBufferCount = std::min(c.inputBufferCount, c.tokensPerBatch * static_cast<int32_t>(t.topK));
    c.inputBufferCount = std::max(c.inputBufferCount, MIN_UNPERMUTE_INPUT_BUFFER_COUNT);
    if (base_tokens < core_tokens) {
        const uint32_t fixed = (static_cast<uint32_t>(c.inputBufferCount) + 1U) * slot_bytes;
        const uint32_t weight_budget = ub > fixed + UNPERMUTE_WEIGHT_ALIGNMENT_RESERVE_BYTES
                                           ? ub - fixed - UNPERMUTE_WEIGHT_ALIGNMENT_RESERVE_BYTES
                                           : 0U;
        const uint32_t expanded = std::min(weight_budget / (t.topK * 4U), core_tokens);
        if (expanded > static_cast<uint32_t>(c.tokensPerBatch)) {
            c.tokensPerBatch = static_cast<int32_t>(expanded);
            set_weight_bytes();
        }
    }
    return c;
}

void SetUnpermuteConfigs(MegaMoeTilingData& t, uint32_t ub)
{
    const uint32_t full = CeilDiv(t.bs, MegaMoeImpl::UnpermuteJobCount(&t));
    const uint32_t active = CeilDiv(t.bs, full);
    const uint32_t tail = t.bs - (active - 1U) * full;
    const bool tail_full = tail == full;
    t.unpermuteFullTokenChunkCoreCount = tail_full ? active : active - 1U;
    t.unpermuteConfigForFullTokenChunk = UnpermuteConfig(t, full, ub);
    t.unpermuteConfigForTailTokenChunk = tail_full ? MegaMoeUnpermuteBufferConfig{} : UnpermuteConfig(t, tail, ub);
}

PlatformInfo GetPlatformInfo()
{
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, "failed to get AscendC platform information");
    uint64_t ub = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    const uint32_t aic = platform->GetCoreNumAic();
    const uint32_t aiv = platform->GetCoreNumAiv();
    TORCH_CHECK(aic > 0 && aiv > 0 && ub > 0, "invalid A5 platform resources");
    return {aic, aiv, static_cast<uint32_t>(ub), platform->CalcTschBlockDim(aiv, aic, aiv),
            platform->GetLibApiWorkSpaceSize()};
}

MegaMoeTilingData MakeTiling(int64_t bs, int64_t h, int64_t hidden_dim, int64_t topk, int64_t local_experts,
                             int64_t world, int64_t max_tokens, int64_t max_recv, bool is_a8w4, int64_t shared_experts,
                             int64_t ranks_per_node, const PlatformInfo& p)
{
    MegaMoeTilingData t{};
    t.moeExpertPerRank = static_cast<uint32_t>(local_experts);
    t.bs = static_cast<uint32_t>(bs);
    t.h = static_cast<uint32_t>(h);
    t.hiddenDim = static_cast<uint32_t>(hidden_dim);
    t.epWorldSize = static_cast<uint32_t>(world);
    t.blockNumPerEP = std::max(1U, p.aic / t.epWorldSize);
    t.numMaxTokensPerRank = static_cast<uint32_t>(max_tokens == 0 ? bs : max_tokens);
    t.maxOutputSize = static_cast<uint32_t>(
        max_recv == 0 ? t.numMaxTokensPerRank * t.epWorldSize * std::min<uint32_t>(topk, local_experts) : max_recv);
    t.topK = static_cast<uint32_t>(topk);
    t.aicNum = p.aic;
    t.blockAivNum = p.aiv;
    t.combineQuantMode = MegaMoeImpl::COMBINE_NO_QUANT;
    t.clampLimit = std::numeric_limits<float>::max();
    t.groupedMatmulMode = is_a8w4 ? MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4 : MegaMoeImpl::GROUPED_MATMUL_MODE_GENERAL;
    t.dispatchRanksPerNode = static_cast<uint32_t>(ranks_per_node);
    const bool hierarchical = ranks_per_node == MegaMoeImpl::HIERARCHICAL_RANKS_PER_HOST && world > ranks_per_node;
    t.topoType = hierarchical ? MegaMoeImpl::TOPO_TYPE_MTE_ROCE : MegaMoeImpl::TOPO_TYPE_MTE;
    TORCH_CHECK(!hierarchical || is_a8w4, "MTE+RoCE MegaMoE requires FP8xFP4 weights");
    TORCH_CHECK(!hierarchical || (p.aic >= MegaMoeImpl::HIERARCHICAL_DISPATCH_WORKERS &&
                                  p.aiv >= 2U * MegaMoeImpl::HIERARCHICAL_DISPATCH_WORKERS),
                "QP8 MegaMoE requires at least 14 AIC/AIV1 pairs");
    TORCH_CHECK(
        !hierarchical || (world == MegaMoeImpl::HIERARCHICAL_WORLD_SIZE && bs <= MegaMoeImpl::HIERARCHICAL_MAX_TOKENS),
        "MTE+RoCE MegaMoE requires two 16-rank hosts and BS in [1,", MegaMoeImpl::HIERARCHICAL_MAX_TOKENS, "]");
#ifndef DEEPEP_MEGAMOE_ROCE
    TORCH_CHECK(!hierarchical, "Rebuild MegaMoE with a RoCE-enabled SHMEM SDK (XSCALE or HNS_1825)");
#endif
    const uint32_t packets = MegaMoeImpl::DispatchPacketCount(AlignUp(t.h, 256U) + AlignUp(CeilDiv(t.h, 32U), 32U));
    t.sharedExpertNum = static_cast<uint32_t>(shared_experts);
    const bool bf16Shape = MegaMoeImpl::SupportsBf16Bs96(&t);
    const uint32_t stripe = (MegaMoeImpl::UseRouteAllGather(&t) || bf16Shape)
                                ? static_cast<uint32_t>(4U * MegaMoeImpl::CalcRailTopkIdsSlotDataBytes(t.bs, t.topK))
                                : 0U;
    // The row probe reserves at least eight 32-byte trailers plus its 32-byte result. Between slices
    // the gateway helper uses eight lane trailers and the next 32-byte line for its broadcast.
    const uint32_t probeBytes = (MegaMoeImpl::DISPATCH_PROBE_ROWS * packets + 1U) * 32U;
    const uint32_t probeReserve = AlignUp(MegaMoeImpl::HIERARCHICAL_ROCE_UB_BYTES + probeBytes, 256U);
    const uint32_t sharedReserve = AlignUp(MegaMoeImpl::HIERARCHICAL_ROCE_UB_BYTES + std::max(stripe, probeBytes), 256U);
    // On a 248 KiB UB the full input stripe would push the concurrent RoCE scratch below 240 KiB.
    // Place the stripe below RoCE only when this makes the routed handoff fit. Its DMA drains at the input barrier.
    const bool splitStripe = bf16Shape && p.ub >= MegaMoeImpl::ROUTED_UB_END + probeReserve &&
                             p.ub < MegaMoeImpl::ROUTED_UB_END + sharedReserve;
    const uint32_t reserved = splitStripe ? stripe + probeReserve : sharedReserve;
    TORCH_CHECK(!hierarchical || p.ub > reserved, "Not enough UB for RoCE and Dispatch probes");
    TORCH_CHECK(!hierarchical || packets * 512U <= 2U * t.h, "packet staging exceeds retired BF16 input");
    const uint32_t stage_ub = hierarchical ? p.ub - reserved : p.ub;
    TORCH_CHECK(!hierarchical || stage_ub >= MegaMoeImpl::CalcGatewayCombineReduceUbBytes(&t),
                "Not enough UB for gateway readiness and FP32 reduction");
    t.roceScratchUbOffset = hierarchical ? stage_ub + (splitStripe ? stripe : 0U) : 0U;
    t.routeStripeUbOffset = splitStripe ? stage_ub : t.roceScratchUbOffset + MegaMoeImpl::HIERARCHICAL_ROCE_UB_BYTES;
    t.combineSyncSlotCountPerExpert = 0;
    t.topkWeightsPrefetch = 0;
    t.maxTilesPerExpert = 0;
    t.actMode = static_cast<uint8_t>(MegaMoeImpl::MegaMoeActMode::SWIGLU);
    t.actSubMode = static_cast<uint8_t>(MegaMoeImpl::MegaMoeActSubMode::DEFAULT);
    t.activationAlpha = 1.0F;
    t.activationBeta = 1.0F;
    // 按本次每卡 BS 选择，不用预分配容量；小 batch 缩短 wave，较早释放 GMM2。
    if (is_a8w4 && t.bs <= MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS) {
        const uint64_t gmm1_tasks_per_m_group =
            CeilDiv<uint64_t>(t.hiddenDim / MegaMoeImpl::ACTIVATION_N_HALF, MegaMoeImpl::GMM1_FUSED_TILE_N);
        t.mGroupsPerWave =
            static_cast<uint32_t>(CeilDiv<uint64_t>(static_cast<uint64_t>(p.aic) * 2U, gmm1_tasks_per_m_group));
    } else {
        // 大 batch 和 A8W8 的预算包括 GMM2 的最低任务量约束。
        const uint64_t gmm1_tiles = CeilDiv<uint64_t>(t.hiddenDim, 256U);
        const uint64_t gmm2_tiles = CeilDiv<uint64_t>(t.h, 256U);
        t.mGroupsPerWave = static_cast<uint32_t>(std::max(
            CeilDiv<uint64_t>(static_cast<uint64_t>(p.aic) * 4U, gmm1_tiles), CeilDiv<uint64_t>(p.aic, gmm2_tiles)));
    }
    t.isPerExpertWeightTensor = false;
    t.dispatchBufferConfig = DispatchConfig(t, bf16Shape ? std::min(stage_ub, MegaMoeImpl::ROUTED_UB_BASE) : stage_ub);
    SetSendMaskConfigs(t, stage_ub);
    SetUnpermuteConfigs(t, stage_ub);
    if (MegaMoeImpl::UseSharedRouteTable(&t) || bf16Shape) {
        const uint64_t record = MegaMoeImpl::CalcRailTopkIdsSlotDataBytes(t.bs, t.topK);
        const uint64_t table = AlignUp<uint64_t>(32ULL * t.moeExpertPerRank * 4U, 256U);
        const uint64_t masks = 2U * AlignUp<uint64_t>(t.bs, 8U) + 8U;
        const uint64_t plan = AlignUp<uint64_t>(static_cast<uint64_t>(t.bs) * t.topK * 4U, 256U) + masks * 4U;
        TORCH_CHECK(plan <= stage_ub, "insufficient UB for compact token plan");
        TORCH_CHECK(table + 16U * record + 16U * 256U <= stage_ub, "insufficient UB for host route histogram");
    }
    return t;
}

void CheckTensor(const torch::Tensor& t, int64_t dims, const char* name)
{
    TORCH_CHECK(t.defined() && t.device().type() == c10::DeviceType::PrivateUse1, name, " must be an NPU tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.dim() == dims, name, " must be ", dims, "D");
}

int64_t WorkspaceBytes(MegaMoeTilingData t, uint32_t system_bytes)
{
    // Both input modes can launch this Plan. Reserve their larger effective layout.
    int64_t bytes = MegaMoeImpl::WorkspaceInfo(nullptr, &t).workspaceSize;
    t.sharedFp8 = true;
    if (MegaMoeImpl::UseBf16Bs96(&t, false)) {
        t.bf16Bs96 = true;
        bytes = std::max(bytes, MegaMoeImpl::WorkspaceInfo(nullptr, &t).workspaceSize);
    }
    const int64_t extra = kReservedWorkspaceBytes + system_bytes;
    TORCH_CHECK(bytes >= 0 && bytes <= std::numeric_limits<int64_t>::max() - extra, "MegaMoE workspace size overflow");
    return bytes + extra;
}

}  // namespace

void LocalScratch::reserve(const torch::Tensor& example, int64_t bytes)
{
    TORCH_CHECK(!frozen_, "Cannot prepare a new Plan after first launch on shared scratch");
    if (storage_.defined()) {
        TORCH_CHECK(storage_.device() == example.device(), "Plans sharing scratch must use the same device");
        if (storage_.numel() >= bytes) return;
        storage_.reset();  // No launch has used this storage. Release it before allocating the larger tensor.
    }
    storage_ = torch::empty({bytes}, example.options().dtype(torch::kUInt8));
}

torch::Tensor& LocalScratch::acquire(const torch::Tensor& input, int64_t bytes)
{
    TORCH_CHECK(storage_.defined() && storage_.device() == input.device() && storage_.numel() >= bytes,
                "Prepared MegaMoE scratch has insufficient capacity or a different device");
    frozen_ = true;
    return storage_;
}

Plan::Plan(torch::Tensor example, int64_t intermediate, int64_t topk, int64_t experts, int64_t world,
           int64_t max_tokens, bool is_a8w4, int64_t shared_experts, int64_t ranks_per_node, uint64_t ffts,
           uint64_t symmetric_address, int64_t symmetric_bytes, std::array<int64_t, 4> envelope, uint32_t domain,
           uint32_t configs, std::shared_ptr<LocalScratch> scratch)
    : scratch_(scratch ? scratch : std::make_shared<LocalScratch>()), ffts_(ffts)
{
    CheckTensor(example, 2, "plan input");
    TORCH_CHECK(c10_npu::getCurrentNPUStream().device_index() == example.get_device(),
                "Prepare the Plan on its input device");
    TORCH_CHECK(example.size(0) > 0 && example.size(0) <= max_tokens && max_tokens <= 65536,
                "Plan BS must be in [1, max_tokens], max_tokens <= 65536");
    TORCH_CHECK(intermediate >= 256 && intermediate <= 4096 && intermediate % 128 == 0,
                "Plan intermediate_hidden must be divisible by 128, in [256,4096]");
    TORCH_CHECK(shared_experts >= 0 && shared_experts <= 8 && (is_a8w4 || shared_experts == 0),
                "Plan shared experts require W4A8, with count in [0,8]");
    TORCH_CHECK(ranks_per_node == 0 || (ranks_per_node > 0 && ranks_per_node <= world && world % ranks_per_node == 0),
                "Plan ranks_per_node must divide EP");
    const auto [root_e, root_bs, root_k, root_h] = envelope;
    TORCH_CHECK(root_e >= experts && root_bs >= max_tokens && root_k >= topk && root_h >= example.size(1),
                "view exceeds root envelope");
    const auto required = buffer_size(world, root_e, root_bs, root_k, root_h, ranks_per_node, configs);
    TORCH_CHECK(symmetric_address != 0 && symmetric_bytes >= required, "MegaMoE symmetric buffer needs ", required,
                " bytes, got ", symmetric_bytes);
    platform_ = GetPlatformInfo();
    tiling_ = MakeTiling(example.size(0), example.size(1), intermediate * 2, topk, experts, world, max_tokens, 0,
                         is_a8w4, shared_experts, ranks_per_node, platform_);
    default_wave_ = tiling_.mGroupsPerWave;
    if (configs > 1 || MegaMoeImpl::UseHierarchicalRoce(&tiling_)) {
        MegaMoeImpl::LayoutArena(world, root_e, root_bs, root_k, root_h, ranks_per_node, domain, configs,
                                 tiling_.arena);
        // The first private record follows the domain's dump and sync header.
        MegaMoeArenaOffsets first{};
        MegaMoeImpl::LayoutArena(world, root_e, root_bs, root_k, root_h, ranks_per_node, 0, configs, first);
        symmetric_address += first.route - tiling_.arena.route;
    }
    static_assert(sizeof(MegaMoeTilingData) == 368, "MegaMoE tiling ABI changed");
    workspace_bytes_ = WorkspaceBytes(tiling_, platform_.system_workspace);
    int64_t capacity = workspace_bytes_;
    if (scratch) {
        TORCH_CHECK(configs > 1 && MegaMoeImpl::UseHierarchicalRoce(&tiling_), "Shared scratch requires multi-config EP32");
        // maxOutputSize is based on view capacity. Of the workspace dimensions only bs varies within a view.
        auto candidate = tiling_;
        const auto limit = std::min<uint32_t>(candidate.numMaxTokensPerRank, MegaMoeImpl::HIERARCHICAL_MAX_TOKENS);
        for (candidate.bs = 1; candidate.bs <= limit; ++candidate.bs) {
            capacity = std::max(capacity, WorkspaceBytes(candidate, platform_.system_workspace));
        }
    } else if (!MegaMoeImpl::UseHierarchicalRoce(&tiling_) && example.size(0) < max_tokens) {
        // The legacy MTE Plan also accepts BS changes up to its advertised capacity.
        auto largest = tiling_;
        largest.bs = max_tokens;
        capacity = WorkspaceBytes(largest, platform_.system_workspace);
    }
    scratch_->reserve(example, capacity);
    context_ = torch::empty({static_cast<int64_t>(sizeof(Mc2Aclnn::Mc2MoeContext))}, example.options().dtype(torch::kUInt8));

    // peer 地址和 context 只在准备阶段解析，不在每次 forward 中重新分配、同步拷贝。
    Mc2Aclnn::Mc2MoeContext context{};
    const int rank = aclshmem_my_pe();
    TORCH_CHECK(rank >= 0 && rank < world && world <= Mc2Aclnn::HCCL_MAX_RANK_SIZE, "Invalid SHMEM rank/world: ", rank,
                "/", world);
    context.epRankId = static_cast<uint32_t>(rank);
    context.rankSizePerServer = static_cast<uint32_t>(world);
    for (int64_t peer = 0; peer < world; ++peer) {
        if (MegaMoeImpl::UseHierarchicalRoce(&tiling_) &&
            MegaMoeImpl::HierarchicalHost(static_cast<uint32_t>(peer)) !=
                MegaMoeImpl::HierarchicalHost(static_cast<uint32_t>(rank))) {
            // Cross-host operations use the local symmetric address plus PE, never
            // an address from the MTE peer table. Keep these entries deliberately null.
            continue;
        }
        void* address = aclshmem_ptr(reinterpret_cast<void*>(symmetric_address), static_cast<int32_t>(peer));
        TORCH_CHECK(address != nullptr, "rank=", rank, " prepare: cannot resolve peer=", peer);
        context.epHcclBuffer_[peer] = reinterpret_cast<uint64_t>(address);
    }
    ASCEND_DEEPEP_CHECK_ACL(
        aclrtMemcpy(context_.data_ptr(), sizeof(context), &context, sizeof(context), ACL_MEMCPY_HOST_TO_DEVICE));
}

std::tuple<torch::Tensor, torch::Tensor> Plan::forward(
    torch::Tensor x, c10::optional<torch::Tensor> x_scales, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor weight1, torch::Tensor weight2, torch::Tensor weight_scales1, torch::Tensor weight_scales2,
    c10::optional<torch::Tensor> timer, c10::optional<torch::Tensor> shared_weight1,
    c10::optional<torch::Tensor> shared_weight2, c10::optional<torch::Tensor> shared_weight_scales1,
    c10::optional<torch::Tensor> shared_weight_scales2, c10::optional<torch::Tensor> routed_table,
    c10::optional<torch::Tensor> shared_table, float activation_clamp, uint64_t sequence,
    c10::optional<torch::Tensor> out)
{
    CheckTensor(x, 2, "x");
    CheckTensor(topk_ids, 2, "topk_ids");
    CheckTensor(topk_weights, 2, "topk_weights");
    CheckTensor(weight1, 3, "weight1");
    CheckTensor(weight2, 3, "weight2");
    CheckTensor(weight_scales1, 4, "weight_scales1");
    CheckTensor(weight_scales2, 4, "weight_scales2");
    const bool prequantized = x_scales.has_value();
    TORCH_CHECK(x.scalar_type() == (prequantized ? c10::ScalarType::Float8_e4m3fn : torch::kBFloat16),
                "x must be BF16, or FP8 E4M3 with E8M0 scales");
    if (prequantized) {
        CheckTensor(*x_scales, 2, "x_scales");
        TORCH_CHECK(x_scales->scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                        x_scales->sizes() == torch::IntArrayRef({x.size(0), CeilDiv(x.size(1), int64_t{32})}),
                    "x_scales must be E8M0 [BS, H/32]");
    }
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32, "topk_ids must be int32");
    TORCH_CHECK(topk_weights.scalar_type() == torch::kFloat32, "topk_weights must be float32");
    const bool is_a8w4 = weight1.scalar_type() == torch::kUInt8;
    if (timer.has_value()) {
#ifndef DEEPEP_MEGAMOE_TIMER
        TORCH_CHECK(false, "Rebuild with DEEPEP_MEGAMOE_TIMER=ON before passing timer");
#endif
        TORCH_CHECK(is_a8w4, "MegaMoE timer is supported only by the A8W4 wave kernel");
        CheckTensor(*timer, 1, "timer");
        TORCH_CHECK(timer->scalar_type() == torch::kInt64, "timer must be int64");
        TORCH_CHECK(timer->numel() == AscendTimer::TOTAL_BUFFER_SIZE, "timer must contain exactly ",
                    AscendTimer::TOTAL_BUFFER_SIZE, " int64 values");
    }
    TORCH_CHECK(weight2.scalar_type() == weight1.scalar_type(), "weight1 and weight2 must use the same dtype");
    TORCH_CHECK(is_a8w4 || weight1.scalar_type() == c10::ScalarType::Float8_e4m3fn,
                "weight1/weight2 must be packed E2M1 uint8 (A8W4) or FP8 E4M3 (A8W8)");
    TORCH_CHECK(weight_scales1.scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                    weight_scales2.scalar_type() == c10::ScalarType::Float8_e8m0fnu,
                "weight scales must be FP8 E8M0 tensors");
    for (const auto* tensor : {&topk_ids, &topk_weights, &weight1, &weight2, &weight_scales1, &weight_scales2}) {
        TORCH_CHECK(tensor->device() == x.device(), "MegaMoE tensors must be on the same NPU");
    }
    for (const auto* tensor : {&x_scales, &timer, &out}) {
        TORCH_CHECK(!tensor->has_value() || tensor->value().device() == x.device(),
                    "optional MegaMoE tensors must be on the same NPU");
    }
    const int64_t bs = x.size(0), h = x.size(1), topk = topk_ids.size(1);
    const int64_t stored = weight1.size(0), hidden = weight1.size(1);
    const int64_t experts = routed_table ? tiling_.moeExpertPerRank : stored;
    TORCH_CHECK(!routed_table || stored == 1, "list exemplar must have one expert");
    TORCH_CHECK(bs > 0 && h >= 1024 && h <= 8192 && h % 32 == 0, "invalid x shape for A5 MegaMoE");
    TORCH_CHECK(topk >= 1 && topk <= 32 && topk_ids.sizes() == topk_weights.sizes() && topk_ids.size(0) == bs,
                "top-k tensors must have matching [bs, topk] shapes");
    TORCH_CHECK(hidden >= 512 && hidden <= 8192 && hidden % 256 == 0, "invalid weight1 hiddenDim");
    const int64_t weight1_last = is_a8w4 ? h / 2 : h;
    const int64_t weight2_last = is_a8w4 ? hidden / 4 : hidden / 2;
    TORCH_CHECK(weight1.size(2) == weight1_last,
                is_a8w4 ? "packed A8W4 weight1 shape must be [local_experts, hiddenDim, h/2]"
                        : "A8W8 weight1 shape must be [local_experts, hiddenDim, h]");
    TORCH_CHECK(weight2.sizes() == torch::IntArrayRef({stored, h, weight2_last}),
                is_a8w4 ? "packed A8W4 weight2 shape must be [local_experts, h, hiddenDim/4]"
                        : "A8W8 weight2 shape must be [local_experts, h, hiddenDim/2]");
    TORCH_CHECK(weight_scales1.sizes() == torch::IntArrayRef({stored, hidden, CeilDiv(h, int64_t{64}), 2}),
                "weight_scales1 shape must be [local_experts, hiddenDim, ceil(h/64), 2]");
    TORCH_CHECK(weight_scales2.sizes() == torch::IntArrayRef({stored, h, CeilDiv(hidden / 2, int64_t{64}), 2}),
                "weight_scales2 shape must be [local_experts, h, ceil(hiddenDim/2/64), 2]");
    TORCH_CHECK(x.device() == context_.device() && (MegaMoeImpl::UseHierarchicalRoce(&tiling_)
                    ? bs == tiling_.bs : bs > 0 && bs <= tiling_.numMaxTokensPerRank) && h == tiling_.h &&
                    hidden == tiling_.hiddenDim && topk == tiling_.topK && experts == tiling_.moeExpertPerRank &&
                    is_a8w4 == (tiling_.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4),
                "Input/device/weights differ from the prepared plan");

    const bool has_shared = shared_weight1.has_value();
    TORCH_CHECK(shared_weight2.has_value() == has_shared && shared_weight_scales1.has_value() == has_shared &&
                    shared_weight_scales2.has_value() == has_shared,
                "all four shared weight and scale tensors must be supplied together");
    int64_t shared_experts = 0;
    if (has_shared) {
        TORCH_CHECK(is_a8w4, "shared experts currently require A8W4 weights");
        CheckTensor(*shared_weight1, 3, "shared_weight1");
        CheckTensor(*shared_weight2, 3, "shared_weight2");
        CheckTensor(*shared_weight_scales1, 4, "shared_weight_scales1");
        CheckTensor(*shared_weight_scales2, 4, "shared_weight_scales2");
        shared_experts = shared_weight1->size(0);
        TORCH_CHECK(shared_experts > 0 && shared_experts <= std::numeric_limits<uint32_t>::max(),
                    "shared expert count must be positive and fit uint32");
        for (const auto* tensor :
             {&*shared_weight1, &*shared_weight2, &*shared_weight_scales1, &*shared_weight_scales2}) {
            TORCH_CHECK(tensor->device() == x.device(), "shared tensors must be on the same device as x");
        }
        const bool fp8 = shared_weight1->scalar_type() == c10::ScalarType::Float8_e4m3fn;
        TORCH_CHECK((fp8 || shared_weight1->scalar_type() == torch::kUInt8) &&
                        shared_weight1->scalar_type() == shared_weight2->scalar_type(),
                    "invalid shared projection types");
        const int64_t packing = fp8 ? 1 : 2;
        TORCH_CHECK(shared_weight_scales1->scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                        shared_weight_scales2->scalar_type() == c10::ScalarType::Float8_e8m0fnu,
                    "shared weight scales must be FP8 E8M0");
        TORCH_CHECK(shared_weight1->sizes() == torch::IntArrayRef({shared_experts, hidden, h / packing}) &&
                        shared_weight2->sizes() == torch::IntArrayRef({shared_experts, h, hidden / (2 * packing)}),
                    "shared weights must match routed H and hiddenDim: [S, hiddenDim, H/2], [S, H, hiddenDim/4]");
        TORCH_CHECK(shared_weight_scales1->sizes() ==
                            torch::IntArrayRef({shared_experts, hidden, CeilDiv(h, int64_t{64}), 2}) &&
                        shared_weight_scales2->sizes() ==
                            torch::IntArrayRef({shared_experts, h, CeilDiv(hidden / 2, int64_t{64}), 2}),
                    "shared scales must match [S, N, ceil(K/64), 2] for each shared weight");
    }

    TORCH_CHECK(
        (shared_table ? shared_experts == 1 && tiling_.sharedExpertNum > 0 : shared_experts == tiling_.sharedExpertNum),
        "Shared experts differ from the prepared plan");
    torch::Tensor y = out.has_value() ? *out : torch::empty(x.sizes(), x.options().dtype(torch::kBFloat16));
    CheckTensor(y, 2, "out");
    TORCH_CHECK(y.device() == x.device() && y.scalar_type() == torch::kBFloat16 && y.sizes() == x.sizes(),
                "out must be BF16 [BS, H] on the input device");
    torch::Tensor expert_tokens = torch::empty({experts}, x.options().dtype(torch::kInt32));

    TORCH_CHECK(!MegaMoeImpl::UseHierarchicalRoce(&tiling_) ||
                    (sequence > 0 && sequence <= std::numeric_limits<uint32_t>::max()),
                "RoCE invocation sequence exhausted; recreate SymmBuffer collectively");
    TORCH_CHECK(activation_clamp >= 0 && activation_clamp <= std::numeric_limits<float>::max(),
                "invalid activation clamp");
    if (bs != tiling_.bs) {
        tiling_ = MakeTiling(bs, h, hidden, topk, experts, tiling_.epWorldSize, tiling_.numMaxTokensPerRank, 0,
                             is_a8w4, tiling_.sharedExpertNum, tiling_.dispatchRanksPerNode, platform_);
        default_wave_ = tiling_.mGroupsPerWave;
        workspace_bytes_ = WorkspaceBytes(tiling_, platform_.system_workspace);
    }
    tiling_.sharedFp8 = has_shared && shared_weight1->scalar_type() == c10::ScalarType::Float8_e4m3fn;
    const bool bf16Bs96 = MegaMoeImpl::UseBf16Bs96(&tiling_, prequantized);
    if (tiling_.bf16Bs96 != bf16Bs96) {
        tiling_.bf16Bs96 = bf16Bs96;
        const uint32_t stageUb = std::min(tiling_.routeStripeUbOffset, tiling_.roceScratchUbOffset);
        SetSendMaskConfigs(tiling_, stageUb);
        SetUnpermuteConfigs(tiling_, stageUb);
    }
    tiling_.mGroupsPerWave = default_wave_;
    if (is_a8w4 && bs <= MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS) {
        const auto tiles = CeilDiv(tiling_.hiddenDim / 2U, MegaMoeImpl::GMM1_FUSED_TILE_N);
        tiling_.mGroupsPerWave = CeilDiv(tiling_.aicNum * (tiling_.sharedFp8 ? 3U : 2U), tiles);
    }
    if (wave_override_) tiling_.mGroupsPerWave = wave_override_;
    tiling_.clampLimit = activation_clamp;
    tiling_.hierarchicalSequence = static_cast<uint32_t>(sequence);
    const auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(stream.device_index() == x.get_device(), "Current NPU stream and prepared Plan must use the same device");
    auto ptr = [](const torch::Tensor& tensor) { return static_cast<uint8_t*>(tensor.data_ptr()); };
    auto opt = [&](const c10::optional<torch::Tensor>& tensor) { return tensor ? ptr(*tensor) : nullptr; };
    tiling_.isPerExpertWeightTensor = routed_table.has_value();
    tiling_.sharedWeightList = shared_table.has_value();
    for (const auto* table : {&routed_table, &shared_table}) {
        if (!*table) continue;
        const auto& t = table->value();
        const int64_t columns = table == &routed_table ? experts : tiling_.sharedExpertNum;
        CheckTensor(t, 2, "expert address table");
        TORCH_CHECK(t.device() == x.device() && t.scalar_type() == torch::kInt64 &&
                        t.sizes() == torch::IntArrayRef({4, columns}),
                    "invalid expert address table");
        c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), stream);
    }
    auto row = [&](const c10::optional<torch::Tensor>& table, unsigned i, uint8_t* contiguous) {
        return table ? ptr(*table) + i * table->size(1) * sizeof(int64_t) : contiguous;
    };
    auto& workspace = scratch_->acquire(x, workspace_bytes_);
    ep32_mega_moe_kernel_do(platform_.block_dim, platform_.ub, stream.stream(), is_a8w4, ptr(context_), ptr(x),
                       opt(x_scales), ptr(topk_ids), ptr(topk_weights), row(routed_table, 0, ptr(weight1)),
                       row(routed_table, 1, ptr(weight2)), row(routed_table, 2, ptr(weight_scales1)),
                       row(routed_table, 3, ptr(weight_scales2)), row(shared_table, 0, opt(shared_weight1)),
                       row(shared_table, 1, opt(shared_weight2)), row(shared_table, 2, opt(shared_weight_scales1)),
                       row(shared_table, 3, opt(shared_weight_scales2)), ptr(y), ptr(expert_tokens), ptr(workspace),
                       opt(timer), reinterpret_cast<const uint8_t*>(&tiling_), ffts_);
    // The direct kernel launch bypasses the PyTorch dispatcher; record that
    // every argument remains live until the current NPU stream reaches it.
    for (const auto* tensor : {&x, &topk_ids, &topk_weights, &weight1, &weight2, &weight_scales1, &weight_scales2,
                               &workspace, &context_, &y, &expert_tokens}) {
        c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
    }
    if (timer.has_value()) {
        c10_npu::NPUCachingAllocator::recordStream(timer->storage().data_ptr(), stream);
    }
    if (has_shared) {
        for (const auto* tensor :
             {&*shared_weight1, &*shared_weight2, &*shared_weight_scales1, &*shared_weight_scales2}) {
            c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
        }
    }
    if (x_scales) {
        c10_npu::NPUCachingAllocator::recordStream(x_scales->storage().data_ptr(), stream);
    }
    return {y, expert_tokens};
}

int64_t buffer_size(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                    int64_t ranks_per_node, uint32_t configs)
{
    TORCH_CHECK(world >= 2 && world <= 128 && experts >= 1 && experts <= 128 && tokens >= 1 && tokens <= 65536 &&
                    topk >= 1 && topk <= 32 && topk <= world * experts && hidden >= 1024 && hidden <= 8192 &&
                    hidden % 64 == 0,
                "Invalid buffer shape");
    TORCH_CHECK(ranks_per_node == 0 || (ranks_per_node > 0 && ranks_per_node <= world && world % ranks_per_node == 0),
                "ranks_per_node must divide EP");
    const bool hierarchical = ranks_per_node == MegaMoeImpl::HIERARCHICAL_RANKS_PER_HOST && world > ranks_per_node;
    TORCH_CHECK(!hierarchical || world == MegaMoeImpl::HIERARCHICAL_WORLD_SIZE,
                "MTE+RoCE MegaMoE currently requires EP32 on two 16-rank hosts");
    if (configs != 1 || hierarchical) {
        MegaMoeArenaOffsets layout{};
        return MegaMoeImpl::LayoutArena(world, experts, tokens, topk, hidden, ranks_per_node, 0, configs, layout);
    }
    // The buffer outlives BS/weight-mode changes. Reserve the decode rail/count
    // layout as well; prefill continues to bind its original device offsets.
    const MegaMoeImpl::PeermemSizeParams params{
        tokens, topk,
        hidden, experts,
        world,  2,
        1,      false,
        false,  hierarchical ? MegaMoeImpl::TOPO_TYPE_MTE_ROCE : MegaMoeImpl::TOPO_TYPE_MTE,
        true,   static_cast<uint32_t>(ranks_per_node)};
    return AlignUp<int64_t>(MegaMoeImpl::EXCEPTION_DUMP_REGION_SIZE + MegaMoeImpl::CalcPeermemLeastSize(params),
                            2LL << 20);
}

}  // namespace deepep::megamoe_ep32
