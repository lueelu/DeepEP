// Copyright (c) 2026, Lu Lu
#pragma once

#include <ubx/kernels/ep_memory_server_dedup_combine_config.h>
#include <ubx/kernels/combine_server_dedup_select.h>
#include <ubx/kernels/combine_return_schedule.h>

namespace UbxCombine {
// M4 has not started computing yet. The caller lends either the idle FP32
// vectors or the not-yet-initialized payload arena. Owned rows are separate;
// no live payload, in-flight output or resident control storage is borrowed.
template <uint32_t Group>
class PartialTaskPlan {
public:
    static constexpr uint32_t kMaxGroups = 16U;

    // On one host every partial result uses peer MTE. Stripe FIRST_HOP
    // rows directly in dispatch order; each owner validates its route later.
    __aicore__ inline bool PrepareTypeOrder(AscendC::LocalTensor<uint8_t> scratch, uint32_t scratchBytes,
                                            AscendC::LocalTensor<int32_t> owned, AscendC::GlobalTensor<int32_t> types,
                                            uint32_t tokens, uint32_t core, uint32_t receivers)
    {
        using namespace AscendC;
        if (!tokens) {
            ends_[0] = 0U;
            return true;
        }
        const uint32_t rows = EpCombineAlign(tokens, 64U);
        const uint32_t vectorBytes = rows * 4U;
        const uint32_t maskBytes = EpCombineAlign((rows + 7U) / 8U, 32U);
        if (2U * vectorBytes + maskBytes > scratchBytes) return false;

        auto compact = scratch.ReinterpretCast<int32_t>();
        auto indices = scratch[vectorBytes].ReinterpretCast<int32_t>();
        auto mask = scratch[2U * vectorBytes];
        DataCopyPad(compact, types, {1U, tokens * 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
        SetFlag<HardEvent::MTE2_V>(7U);
        WaitFlag<HardEvent::MTE2_V>(7U);
        Compares(mask, compact, int32_t(deep_ep::EpServerDedupTokenType::FirstHop), CMPMODE::EQ, rows);
        CreateVecIndex(indices, int32_t(0), tokens);
        PipeBarrier<PIPE_V>();
        uint64_t selected = 0;
        GatherMask(compact, indices, mask.ReinterpretCast<uint32_t>(), true, tokens, {1U, 1U, 0U, 0U}, selected);
        SetFlag<HardEvent::V_S>(7U);
        WaitFlag<HardEvent::V_S>(7U);
        uint32_t count = 0U;
        for (uint32_t task = core; task < selected; task += receivers) owned.SetValue(count++, compact.GetValue(task));
        ends_[0] = count;
        return true;
    }

    __aicore__ inline bool Prepare(AscendC::LocalTensor<uint8_t> scratch, uint32_t scratchBytes,
                                   AscendC::LocalTensor<int32_t> ownedRows, AscendC::GlobalTensor<int32_t> types,
                                   AscendC::GlobalTensor<int32_t> routes, uint32_t tokens, uint32_t world,
                                   uint32_t rank, uint32_t localCore, uint32_t recvCores)
    {
        using namespace AscendC;
        const uint32_t groups = world / Group;
        const uint32_t rows = EpCombineAlign(tokens, 64U);
        if (groups > kMaxGroups || EpCombineM4ScanBytes(rows) > scratchBytes) return false;

        if (tokens == 0U) {
            for (uint32_t step = 0; step < groups; ++step) ends_[step] = 0U;
            return true;
        }
        const uint32_t vectorBytes = EpCombineAlign(rows * 4U, 256U);
        const uint32_t maskBytes = EpCombineAlign((rows + 7U) / 8U, 32U);
        auto table = scratch.ReinterpretCast<int32_t>();
        auto ranks = scratch[rows * 12U].ReinterpretCast<int32_t>();
        auto indices = scratch[rows * 12U + vectorBytes].ReinterpretCast<int32_t>();
        auto typeMask = scratch[rows * 12U + 2U * vectorBytes];
        auto mask = typeMask[maskBytes], upper = mask[maskBytes];

        DataCopyPad(ranks, types, {1U, tokens * 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
        DataCopyPad(table, routes, {1U, tokens * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
        SetFlag<HardEvent::MTE2_V>(7U);
        WaitFlag<HardEvent::MTE2_V>(7U);

        Compares(typeMask, ranks, int32_t(2), CMPMODE::EQ, rows);
        CreateVecIndex(indices, int32_t(0), tokens);
        PipeBarrier<PIPE_V>();
        Muls(indices, indices, int32_t(12), tokens);
        PipeBarrier<PIPE_V>();
        Gather(ranks, table, indices.ReinterpretCast<uint32_t>(), 0U, tokens);
        PipeBarrier<PIPE_V>();
        CreateVecIndex(indices, int32_t(0), tokens);
        PipeBarrier<PIPE_V>();

        // Validate only FIRST_HOP source ranks: TERMINAL rows store slot IDs
        // in the same column. Validation and traversal match the baseline.
        uint64_t typed = 0U, valid = 0U;
        GatherMask(table, indices, typeMask.ReinterpretCast<uint32_t>(), true, tokens, {1U, 1U, 0U, 0U}, typed);
        ServerDedupRankMask(mask, upper, ranks, 0, int32_t(world), tokens);
        And(mask.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(), typeMask.ReinterpretCast<uint16_t>(),
            int32_t((tokens + 15U) / 16U));
        PipeBarrier<PIPE_V>();
        GatherMask(table, indices, mask.ReinterpretCast<uint32_t>(), true, tokens, {1U, 1U, 0U, 0U}, valid);
        SetFlag<HardEvent::V_S>(7U);
        WaitFlag<HardEvent::V_S>(7U);
        if (valid != typed) {
            Trap();
            return false;
        }

        uint32_t filterRows = tokens;
        uint32_t owner = 0U, count = 0U;
        for (uint32_t step = 0; step < groups; ++step) {
            const uint32_t server = CombineReturnServer<Group>(groups, rank / Group, step);
            ServerDedupRankMask(mask, upper, ranks, int32_t(server * Group), int32_t((server + 1U) * Group),
                                filterRows);
            And(mask.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(),
                typeMask.ReinterpretCast<uint16_t>(), int32_t((tokens + 15U) / 16U));
            PipeBarrier<PIPE_V>();
            uint64_t selected = 0U;
            GatherMask(table, indices, mask.ReinterpretCast<uint32_t>(), true, filterRows, {1U, 1U, 0U, 0U}, selected);
            SetFlag<HardEvent::V_S>(7U);
            WaitFlag<HardEvent::V_S>(7U);
            const uint32_t first = ServerDedupFirstOwned(localCore, owner, recvCores);
            owner = (owner + uint32_t(selected)) % recvCores;
            for (uint32_t task = first; task < uint32_t(selected); task += recvCores)
                ownedRows.SetValue(count++, table.GetValue(task));
            ends_[step] = count;
        }

        return true;
    }

    __aicore__ inline uint32_t End(uint32_t step) const
    {
        return ends_[step];
    }

private:
    uint32_t ends_[kMaxGroups] = {};
};
}  // namespace UbxCombine
