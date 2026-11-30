// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "forward.hpp"
#include "arena.hpp"
#include "csrc/jit/mega_moe_jit.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

#include <acl/acl.h>
#include "shmem.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"

#include "csrc/check.hpp"
#include "kernels/mega_moe_common/common/ascend_timer_v2.hpp"
#include "kernels/mega_moe_common/common/mega_moe_constants.hpp"
#include "kernels/mega_moe_common/common/mega_moe_workspace.hpp"
#include "kernels/mega_moe_common/mc2_common/mc2_moe_context.hpp"

namespace deepep::megamoe_ep32 {
namespace {

using megamoe::AlignUp;
using megamoe::CeilDiv;
using megamoe::CheckTensor;
using megamoe::GetPlatformInfo;
using megamoe::SetUnpermuteConfigs;

uint32_t DispatchCopyBytes(const MegaMoeTilingData& t)
{
    const uint32_t token = AlignUp(t.h, uint32_t{256});
    const uint32_t scale = AlignUp(CeilDiv(t.h, uint32_t{32}), uint32_t{32});
    return MegaMoeImpl::UseHierarchicalRoce(&t) ? MegaMoeImpl::DispatchPacketCount(token + scale) * 480U
                                                : token + scale;
}

MegaMoeSendMaskBufferConfig SendMaskConfig(const MegaMoeTilingData& t, uint32_t fixed, uint32_t owned_experts,
                                           uint32_t ub)
{
    if (!MegaMoeImpl::UseRouteAllGather(&t)) {
        return megamoe::SendMaskConfig(t.numMaxTokensPerRank, t.topK, fixed, owned_experts, ub,
                                      MegaMoeImpl::UseDecodeRailRouting(&t));
    }
    MegaMoeSendMaskBufferConfig c{};
    const uint32_t words =
        CeilDiv(t.bs * t.topK, MegaMoeImpl::RAIL_PACKET_DATA_WORDS) * MegaMoeImpl::RAIL_PACKET_WORDS;
    c.routeItemsPerBatch = static_cast<int32_t>(AlignUp(words, 256U));
    c.routeBatchCount = 1;
    c.bufferCount = MIN_SEND_MASK_BUFFER_COUNT;
    const uint32_t indices = AlignUp(t.bs, 32U) * t.moeExpertPerRank * sizeof(int32_t);
    c.bufferBytes = std::max(megamoe::RouteSlotBytes(c.routeItemsPerBatch, t.topK),
                             AlignUp(CeilDiv(indices, static_cast<uint32_t>(c.bufferCount)), 32U));
    TORCH_CHECK(
        fixed + 2ULL * c.routeItemsPerBatch * 4U + static_cast<uint64_t>(c.bufferCount) * c.bufferBytes <= ub,
        "Insufficient UB for gathered routes");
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

MegaMoeTilingData MakeTiling(int64_t bs, int64_t h, int64_t hidden_dim, int64_t topk, int64_t local_experts,
                             int64_t world, int64_t max_tokens, int64_t max_recv, bool is_a8w4, int64_t shared_experts,
                             int64_t ranks_per_node, const megamoe::PlatformInfo& p)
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
    const bool bf16Shape = MegaMoeImpl::SupportsBf16Decode(&t);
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
    t.mGroupsPerWave = megamoe::DefaultWaveGroups(t.bs, t.hiddenDim, t.h, p.aic, is_a8w4);
    t.isPerExpertWeightTensor = false;
    const uint32_t minRouteItems = hierarchical ? MegaMoeImpl::HIERARCHICAL_RANKS_PER_HOST * AlignUp(t.bs, 8U) : 0U;
    const uint32_t dispatchUb = bf16Shape ? std::min(stage_ub, MegaMoeImpl::ROUTED_UB_BASE) : stage_ub;
    t.dispatchBufferConfig = megamoe::DispatchConfig(t.numMaxTokensPerRank, t.epWorldSize, t.moeExpertPerRank,
                                                    DispatchCopyBytes(t), dispatchUb, minRouteItems);
    SetSendMaskConfigs(t, stage_ub);
    SetUnpermuteConfigs(t, MegaMoeImpl::UnpermuteJobCount(&t), stage_ub);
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

int64_t WorkspaceBytes(MegaMoeTilingData t, uint32_t system_bytes)
{
    // Both input modes can launch this Plan. Reserve their larger effective layout.
    int64_t bytes = MegaMoeImpl::WorkspaceInfo(nullptr, &t).workspaceSize;
    t.sharedFp8 = true;
    if (MegaMoeImpl::UseBf16Decode(&t, false)) {
        t.bf16Decode = true;
        bytes = std::max(bytes, MegaMoeImpl::WorkspaceInfo(nullptr, &t).workspaceSize);
    }
    const int64_t extra = megamoe::kReservedWorkspaceBytes + system_bytes;
    TORCH_CHECK(bytes >= 0 && bytes <= std::numeric_limits<int64_t>::max() - extra, "MegaMoE workspace size overflow");
    return bytes + extra;
}

}  // namespace

// The first launch allocates the largest requirement registered by the root and its views.
struct LocalScratch {
    int64_t bytes = 0;
    uint64_t domains = 0;
    torch::Tensor storage;
};

int64_t timer_elements() { return AscendTimer::TOTAL_BUFFER_SIZE; }

Plan::~Plan() = default;
uint32_t Plan::effective_wave() const { return tiling_storage_->mGroupsPerWave; }
bool Plan::bf16_decode_active(uint32_t bs) const
{
    return tiling_storage_->bf16Decode && (bs == 0U || bs == tiling_storage_->bs);
}

Plan::Plan(torch::Tensor example, int64_t intermediate, int64_t topk, int64_t experts, int64_t world,
           int64_t max_tokens, int64_t shared_experts, int64_t ranks_per_node,
           uint64_t symmetric_address, int64_t symmetric_bytes, int64_t private_offset, uint32_t domain, Plan* base)
    : tiling_storage_(std::make_unique<Ep32TilingData>())
{
    auto& tiling_ = *tiling_storage_;
    TORCH_CHECK(c10_npu::getCurrentNPUStream().device_index() == example.get_device(),
                "Prepare the Plan on its input device");
    platform_ = GetPlatformInfo();
    tiling_ = MakeTiling(example.size(0), example.size(1), intermediate * 2, topk, experts, world, max_tokens, 0,
                         true, shared_experts, ranks_per_node, platform_);
    default_wave_ = tiling_.mGroupsPerWave;
    int64_t controls, payload;
    MegaMoeImpl::LayoutArena(world, experts, max_tokens, topk, example.size(1), ranks_per_node, domain,
                             private_offset, symmetric_bytes, tiling_.arena, controls, payload);
    TORCH_CHECK(domain < 64 && private_offset >= 0 && private_offset % 512 == 0 &&
                private_offset + controls <= symmetric_bytes - payload, "Invalid EP32 view allocation");
    static_assert(sizeof(Ep32TilingData) == 368, "MegaMoE tiling ABI changed");
    workspace_bytes_ = 0;
    auto candidate = tiling_;
    for (candidate.bs = 1; candidate.bs <= max_tokens; ++candidate.bs)
        workspace_bytes_ = std::max(workspace_bytes_, WorkspaceBytes(candidate, platform_.system_workspace));
    scratch_ = base ? base->scratch_ : std::make_shared<LocalScratch>();
    scratch_->bytes = std::max(scratch_->bytes, workspace_bytes_);
    if (base) {
        // All ranks have drained the shared stream. Reused flags or packet trailers must
        // never match the first epoch of a newly constructed view.
        auto clear = [](uint64_t address, size_t bytes) {
            ASCEND_DEEPEP_CHECK_ACL(aclrtMemset(reinterpret_cast<void*>(address), bytes, 0, bytes));
        };
        clear(symmetric_address + private_offset, controls);
        if (scratch_->domains & (uint64_t{1} << domain))
            clear(symmetric_address + symmetric_bytes - payload, payload);
    }
    scratch_->domains |= uint64_t{1} << domain;
    symmetric_address += private_offset;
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

void Plan::launch(megamoe::MteLaunchArgs& args, const torch::Tensor& x, const c10_npu::NPUStream& stream,
                  const c10::optional<torch::Tensor>& routed_table, const c10::optional<torch::Tensor>& shared_table,
                  bool shared_fp8, bool int64_ids, float activation_clamp, uint64_t sequence)
{
    auto& tiling_ = *tiling_storage_;
    const auto bs = x.size(0), h = x.size(1);
    const auto topk = tiling_.topK, experts = tiling_.moeExpertPerRank, hidden = tiling_.hiddenDim;
    TORCH_CHECK(h >= 1024 && h <= 8192 && h % 32 == 0 && topk >= 1 && topk <= 32, "Invalid EP32 input shape");
    TORCH_CHECK(!MegaMoeImpl::UseHierarchicalRoce(&tiling_) ||
                    (sequence > 0 && sequence <= std::numeric_limits<uint32_t>::max()),
                "RoCE invocation sequence exhausted; recreate SymmBuffer collectively");
    TORCH_CHECK(activation_clamp >= 0 && activation_clamp <= std::numeric_limits<float>::max(),
                "invalid activation clamp");
    if (bs != tiling_.bs) {
        const auto arena = tiling_.arena;
        tiling_ = MakeTiling(bs, h, hidden, topk, experts, tiling_.epWorldSize, tiling_.numMaxTokensPerRank, 0,
                             true, tiling_.sharedExpertNum, tiling_.dispatchRanksPerNode, platform_);
        default_wave_ = tiling_.mGroupsPerWave;
        tiling_.arena = arena;
    }
    tiling_.sharedFp8 = shared_fp8;
    const bool bf16Decode = MegaMoeImpl::UseBf16Decode(&tiling_, args.x_scales != nullptr);
    if (tiling_.bf16Decode != bf16Decode) {
        tiling_.bf16Decode = bf16Decode;
        const uint32_t stageUb = std::min(tiling_.routeStripeUbOffset, tiling_.roceScratchUbOffset);
        SetSendMaskConfigs(tiling_, stageUb);
        SetUnpermuteConfigs(tiling_, MegaMoeImpl::UnpermuteJobCount(&tiling_), stageUb);
    }
    tiling_.mGroupsPerWave = default_wave_;
    if (bs <= MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS) {
        const auto tiles = CeilDiv(tiling_.hiddenDim / 2U, MegaMoeImpl::GMM1_FUSED_TILE_N);
        tiling_.mGroupsPerWave = CeilDiv(tiling_.aicNum * (tiling_.sharedFp8 ? 3U : 2U), tiles);
    }
    tiling_.clampLimit = activation_clamp;
    tiling_.hierarchicalSequence = static_cast<uint32_t>(sequence);
    TORCH_CHECK(stream.device_index() == x.get_device(), "Current NPU stream and prepared Plan must use the same device");
    tiling_.isPerExpertWeightTensor = routed_table.has_value();
    tiling_.sharedWeightList = shared_table.has_value();
    auto bind_table = [&](const c10::optional<torch::Tensor>& table, int64_t columns,
                          uint8_t*& w1, uint8_t*& w2, uint8_t*& s1, uint8_t*& s2) {
        if (!table) return;
        CheckTensor(*table, 2, "expert address table");
        TORCH_CHECK(table->device() == x.device() && table->scalar_type() == torch::kInt64 &&
                        table->sizes() == torch::IntArrayRef({4, columns}),
                    "invalid expert address table");
        auto* rows = table->data_ptr<int64_t>();
        w1 = reinterpret_cast<uint8_t*>(rows);
        w2 = reinterpret_cast<uint8_t*>(rows + columns);
        s1 = reinterpret_cast<uint8_t*>(rows + 2 * columns);
        s2 = reinterpret_cast<uint8_t*>(rows + 3 * columns);
    };
    bind_table(routed_table, experts, args.weight1, args.weight2, args.weight_scales1, args.weight_scales2);
    bind_table(shared_table, tiling_.sharedExpertNum, args.shared_weight1, args.shared_weight2,
               args.shared_weight_scales1, args.shared_weight_scales2);
    if (!workspace_.defined()) {
        auto& storage = scratch_->storage;
        if (!storage.defined() || storage.nbytes() < static_cast<size_t>(scratch_->bytes))
            storage = torch::empty({scratch_->bytes}, x.options().dtype(torch::kUInt8));
        // A later, larger view may grow the shared backing. Keep captured addresses alive.
        workspace_ = storage;
    }
    args.workspace = static_cast<uint8_t*>(workspace_.data_ptr());
    args.context = static_cast<uint8_t*>(context_.data_ptr());
    args.tiling = reinterpret_cast<const uint8_t*>(&tiling_);
    megamoe::launch_ep32_jit(platform_.block_dim, platform_.ub, stream.stream(), args,
                             bs <= MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS, int64_ids);
    c10_npu::NPUCachingAllocator::recordStream(workspace_.storage().data_ptr(), stream);
    c10_npu::NPUCachingAllocator::recordStream(context_.storage().data_ptr(), stream);
}

std::array<int64_t, 3> layout(int64_t experts, int64_t tokens, int64_t topk, int64_t hidden)
{
    TORCH_CHECK(experts >= 1 && experts <= 128 && tokens >= 1 && tokens <= 256 && topk >= 1 && topk <= 32 &&
                hidden >= 1024 && hidden <= 8192 && hidden % 64 == 0, "Invalid EP32 buffer shape");
    int64_t controls, payload;
    MegaMoeArenaOffsets offsets{};
    auto capacity = MegaMoeImpl::LayoutArena(32, experts, tokens, topk, hidden, 16, 0, 0, 0, offsets, controls, payload);
    return {capacity, controls, payload};
}
}  // namespace deepep::megamoe_ep32
