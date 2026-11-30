// Copyright (c) 2026, Lu Lu
#pragma once

#include <stdexcept>
#include "kernels/mega_moe_common/common/mega_moe_peermem.hpp"
#include "kernels/mega_moe_common/common/mega_moe_workspace.hpp"

namespace MegaMoeImpl {
// Private control records grow from the front. Transient payloads share the end of the root allocation.
inline int64_t LayoutArena(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t h,
                           int64_t ranks_per_node, uint32_t domain, int64_t private_offset, int64_t capacity, MegaMoeArenaOffsets& out,
                           int64_t& control_bytes, int64_t& payload_bytes)
{
    const bool roce = ranks_per_node == 16 && world == 32;
    const int64_t dump = EXCEPTION_DUMP_REGION_SIZE;
    int64_t offset = dump + PEERMEM_DATA_OFFSET;
    auto reserve = [&](int64_t bytes) {
        const int64_t start = offset;
        offset += Ops::Base::CeilAlign(bytes, int64_t{512});
        return start;
    };
    const int64_t slot =
        CalcRailTopkIdsSlotDataBytes(tokens, topk) + (roce ? CalcCombineWeightsBytes(tokens, topk) : 0);
    const int64_t rails = CalcServerNum(world, RailServerSize(static_cast<uint32_t>(ranks_per_node)));
    out.counts = reserve(CalcMteExpertCountRecvSize(experts, world)) - dump;
    out.rail = reserve(rails * slot) - dump;
    out.control = reserve(roce ? static_cast<int64_t>(HierarchicalSignal::Count) * 512 : 0) - dump;
    out.ready = reserve(roce ? 16 * 512 : 0) - dump;
    out.commit = reserve(roce ? HIERARCHICAL_COMBINE_QPS * 512 : 0) - dump;
    out.compact = reserve(roce ? (1 + 2 * tokens) * 4 : 0) - dump;
    out.gather = reserve(roce ? world * CalcRailTopkIdsSlotDataBytes(tokens, topk) : 0) - dump;
    out.closure = reserve(roce ? PLAN_FLAG_SLOTS * HIERARCHICAL_FLAG_BYTES : 0) - dump;
    control_bytes = offset;
    const int64_t origin = private_offset + dump;
    offset = 0;
    const int64_t plain = CalcQuantTokenScaleBytes(h, 1, topk, false);
    const int64_t packet = Ops::Base::CeilDiv(plain, int64_t{480}) * 512;
    out.route = reserve(Ops::Base::CeilAlign(tokens, int64_t{32}) * 4 * experts * world) - origin;
    out.quant = reserve(tokens * plain) - origin;
    out.combine = reserve(tokens * topk * h * 2) - origin;
    out.relay = reserve(roce ? tokens * packet : 0) - origin;
    out.packetSend = reserve(roce ? tokens * packet : 0) - origin;
    out.gateway = reserve(roce ? CalcGatewayCombineBytes(tokens, topk, h) : 0) - origin;
    out.partialSend = reserve(roce ? tokens * h * 4 : 0) - origin;
    out.partialRecv = reserve(roce ? tokens * h * 4 : 0) - origin;
    payload_bytes = offset;
    // Views have private control slots at the front and reuse the payload at the end.
    const int64_t payload_begin = capacity - payload_bytes;
    for (auto* field : {&out.route, &out.quant, &out.combine, &out.relay, &out.packetSend,
                        &out.gateway, &out.partialSend, &out.partialRecv})
        *field += payload_begin;
    out.domain = domain;
    out.domainBits = 6;
    return Ops::Base::CeilAlign(control_bytes * 16 + payload_bytes, int64_t{2} << 20);
}
}  // namespace MegaMoeImpl
