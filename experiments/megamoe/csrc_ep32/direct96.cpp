// Copyright (c) 2026, Lu Lu
#include "direct96.hpp"
#include "arena.hpp"
#include "kernels/mega_moe_ep32/direct96/layout.hpp"

namespace deepep::megamoe_ep32 {
namespace {
using namespace MegaMoeImpl;
namespace D = MegaMoeImpl::Direct96;

// Private prefix of each native window. Distinct epoch domains allow both protocols to
// share packet inboxes and local outputs without accepting a stale packet on variant switches.
int64_t Layout(MegaMoeArenaOffsets& a)
{
    int64_t pos = PEERMEM_DATA_OFFSET;
    auto take = [&](int64_t n) {
        const int64_t begin = pos;
        pos += Ops::Base::CeilAlign(n, int64_t{D::line});
        return begin;
    };
    a.counts = take(32 * 16 * sizeof(int32_t));  // 13 counts + two pads + full sequence
    a.rail = take(2 * (D::rail + CalcCombineWeightsBytes(D::tokens, 6)));
    a.relay = take(D::tokens * D::row);
    a.control = take((static_cast<uint32_t>(HierarchicalSignal::Count) + D::lanes - HIERARCHICAL_DISPATCH_QPS) * D::line);
    a.ready = take(D::lanes * D::line);
    a.partialRecv = take(D::tokens * D::partial);
    a.commit = take(D::queues * D::line);
    a.compact = take(((2 * D::tokens + 8) / 8) * 32);
    a.gather = take(32 * D::rail + 32 * D::line);
    a.closure = take((RETURN_PLAN_SLOT + 1) * D::line);
    a.partialSend = take(D::sendBytes + D::ticketBytes) + D::line;
    a.domain = 1;
    a.domainBits = 6;
    return Ops::Base::CeilAlign(EXCEPTION_DUMP_REGION_SIZE + pos, int64_t{D::bank});
}
}  // namespace

int64_t Direct96Bytes()
{
    MegaMoeArenaOffsets offsets{};
    return Layout(offsets);
}

void PrepareDirect96(Direct96Tiling& plan, const Ep32TilingData& t)
{
    auto fits = [](const MegaMoeSendMaskBufferConfig& c) {
        return c.routeItemsPerBatch >= D::items && c.bufferCount * c.bufferBytes >= D::experts * D::tokens * 4U;
    };
    if (t.bs != D::tokens || t.numMaxTokensPerRank != D::tokens || t.maxOutputSize != 32 * D::items ||
        t.moeExpertPerRank != D::experts || t.topK != 6 || t.h != 5120 || t.hiddenDim != 4608 ||
        t.epWorldSize != 32 || t.dispatchRanksPerNode != 16 || !t.sharedFp8 || !NativeSplitFirstWave(&t) ||
        t.aicNum != 28 || t.blockAivNum != 56 || t.sharedExpertNum != 1 ||
        !fits(t.sendMaskConfigForCoreWithExtraExpert) || !fits(t.sendMaskConfigForCoreWithoutExtraExpert) ||
        t.dispatchBufferConfig.copyBufferBytes < D::row || t.dispatchBufferConfig.routeItemsPerBatch < 512 ||
        CalcRailTopkIdsSlotDataBytes(t.bs, t.topK, true) != D::rail)
        throw std::invalid_argument("Invalid EP32 direct BS96 plan");
    plan = t;
    auto& a = plan.arena;
    const auto base = Layout(a);
    // Native arena follows the private prefix. Its raw C-row span precedes 32*C inbox rows.
    // Right-align the 96 raw rows so that all inbox packet tails stay at packet tails.
    a.route = base + t.arena.route;
    a.quant = base + t.arena.quant;
    a.combine = base + t.arena.combine;
    a.packetSend = base + t.arena.packetSend + (t.arena.gateway - t.arena.packetSend) / 33 - D::tokens * D::row;
    a.gateway = base + t.arena.gateway;
}
}  // namespace deepep::megamoe_ep32
