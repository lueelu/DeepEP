// Copyright (c) 2026, Lu Lu
#pragma once

#include <initializer_list>
#include <stdexcept>
#include "kernels/mega_moe_common/common/mega_moe_peermem.hpp"
#include "kernels/mega_moe_common/common/mega_moe_workspace.hpp"

namespace MegaMoeImpl {
// Private control records grow from the front. Transient payloads share the end of the root allocation.
inline int64_t LayoutArena(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t h,
                           int64_t ranks_per_node, uint32_t domain, int64_t private_offset, int64_t capacity, MegaMoeArenaOffsets& out,
                           int64_t& control_bytes, int64_t& payload_bytes, bool native = false)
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
        CalcRailTopkIdsSlotDataBytes(tokens, topk, native) + (roce ? CalcCombineWeightsBytes(tokens, topk) : 0);
    const int64_t rails = CalcServerNum(world, RailServerSize(static_cast<uint32_t>(ranks_per_node)));
    out.counts = reserve(CalcMteExpertCountRecvSize(experts, world)) - dump;
    out.rail = reserve(rails * slot) - dump;
    out.control = reserve(roce ? (static_cast<int64_t>(HierarchicalSignal::Count) + (native ? 16 - HIERARCHICAL_DISPATCH_QPS : 0)) * 512 : 0) - dump;
    out.ready = reserve(roce ? 16 * 512 : 0) - dump;
    out.commit = reserve(roce ? (native ? 28 : HIERARCHICAL_COMBINE_QPS) * 512 : 0) - dump;
    out.compact = reserve(roce ? ((2 * tokens + 8) / 8) * 32 : 0) - dump;
    out.gather = reserve(roce ? world * CalcRailTopkIdsSlotDataBytes(tokens, topk, native) + (native ? 32 * 512 : 0) : 0) - dump;
    out.closure = reserve(roce ? (PLAN_FLAG_SLOTS + (native ? 1U + BF16_DECODE_AICS : 0U)) * HIERARCHICAL_FLAG_BYTES : 0) - dump;
    control_bytes = offset;
    const int64_t origin = private_offset + dump;
    offset = 0;
    const int64_t plain = CalcQuantTokenScaleBytes(h, 1, topk, false);
    const int64_t packet = Ops::Base::CeilDiv(plain, int64_t{480}) * 512;
    out.route = reserve(Ops::Base::CeilAlign(tokens, int64_t{32}) * 4 * experts * world) - origin;
    out.quant = reserve(tokens * plain) - origin;
    out.combine = reserve(tokens * topk * h * 2) - origin;
    out.relay = reserve(roce ? tokens * packet : 0) - origin;
    out.packetSend = reserve(roce ? tokens * packet * (native ? 33 : 1) : 0) - origin;
    const int64_t row = native ? DispatchPacketCount(h * 2) * 512 : CalcGatewayCombinePacketRowBytes(h);
    out.gateway = reserve(roce ? tokens * topk * row : 0) - origin;
    out.partialSend = reserve(roce ? tokens * (h * 4 + (native ? 32 : 0)) : 0) - origin;
    out.partialRecv = reserve(roce ? tokens * (h * 4 + (native ? 32 : 0)) : 0) - origin;
    payload_bytes = offset;
    // Views have private control slots at the front and reuse the payload at the end.
    const int64_t payload_begin = native ? control_bytes : capacity - payload_bytes;
    for (auto* field : {&out.route, &out.quant, &out.combine, &out.relay, &out.packetSend,
                        &out.gateway, &out.partialSend, &out.partialRecv})
        *field += payload_begin;
    out.domain = domain;
    out.domainBits = 6;
    if (native) return Ops::Base::CeilAlign(control_bytes + payload_bytes, int64_t{2} << 20);
    return Ops::Base::CeilAlign(control_bytes * 16 + payload_bytes, int64_t{2} << 20);
}

inline int64_t NativeArena(int64_t tokens, int64_t experts, int64_t topk, MegaMoeArenaOffsets& offsets, int64_t h = 5120)
{
    int64_t control, payload;
    return LayoutArena(32, experts, tokens, topk, h, 16, 0, 0, 0,
                       offsets, control, payload, true);
}
}  // namespace MegaMoeImpl
