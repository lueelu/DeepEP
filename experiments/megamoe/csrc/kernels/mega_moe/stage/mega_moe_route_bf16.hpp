// Copyright (c) 2026, Lu Lu
// Modified by xixing 2026

#pragma once

#include "common/mega_moe_utils.hpp"
#include "mega_moe_route_compact.hpp"
#include "mc2_common/mc2_kernel_utils.hpp"

namespace MegaMoeImpl {
namespace Bf16Route {

using namespace AscendC;

constexpr uint32_t kIndexBatch = 64;

// Publish this call's route table, including when backward follows a newer microbatch.
__aicore__ inline void PublishDispatchInput(GM_ADDR input, GM_ADDR sourceTokens, GM_ADDR rows, GM_ADDR routeIndices,
                                            uint32_t m, uint32_t hidden, uint32_t topK, uint32_t core, uint32_t cores,
                                            LocalTensor<uint8_t> scratch, uint32_t skippedRoutes = 0)
{
    MegaMoeImpl::CopyContiguous(sourceTokens, input, uint64_t(m) * hidden * sizeof(bfloat16_t), core, cores, scratch);
    MegaMoeImpl::CopyContiguous(routeIndices, rows, (uint64_t(m) * topK - skippedRoutes) * sizeof(int32_t), core, cores,
                                scratch);
}

template <class Visit>
__aicore__ inline void ForEachSourceToken(GlobalTensor<int32_t> routeIds, LocalTensor<int32_t> indices, uint32_t rows,
                                          uint32_t topK, Visit visit)
{
    for (uint32_t begin = 0; begin < rows; begin += kIndexBatch) {
        const uint32_t count = rows - begin < kIndexBatch ? rows - begin : kIndexBatch;
        DataCopyPad(indices, routeIds[begin], {1U, count * uint32_t(sizeof(int32_t)), 0U, 0U, 0U},
                    DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0U});
        MegaMoeImpl::SyncCopyStage<HardEvent::MTE2_S>();
        for (uint32_t i = 0; i < count; ++i) {
            visit(begin + i, static_cast<uint32_t>(indices.GetValue(i)) / topK);
        }
        MegaMoeImpl::SyncCopyStage<HardEvent::S_MTE2>();
    }
}

constexpr uint32_t kBatch = 8192;

struct CompactScratch {
    LocalTensor<int32_t> ids;
    LocalTensor<int32_t> indices;
    LocalTensor<int32_t> routes;
    LocalTensor<uint8_t> mask;
};

__aicore__ inline void StoreRoutes(GlobalTensor<int32_t>& rows, LocalTensor<int32_t> routes, uint32_t first,
                                   uint32_t count)
{
    if (count == 0) return;
    SyncFunc<HardEvent::V_MTE3>();
    DataCopyPad(rows[first], routes, {1U, count * 4U, 0U, 0U, 0U});
    SyncFunc<HardEvent::MTE3_V>();
}

// The first pass publishes source counts. The second places each stable list in
// its exact expert interval without reserving a worst-case list per expert.
template <bool Store>
__aicore__ inline uint32_t ScanExpert(CompactScratch& ub, GlobalTensor<int32_t>& ids, GlobalTensor<int32_t>& rows,
                                      int32_t expert, uint32_t items, uint32_t firstRow)
{
    uint32_t count = 0;
    for (uint32_t first = 0; first < items; first += kBatch) {
        const uint32_t n = items - first < kBatch ? items - first : kBatch;
        DataCopyPad(ub.ids, ids[first], {1U, n * 4U, 0U, 0U, 0U}, DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0U});
        SyncFunc<HardEvent::MTE2_V>();
        CreateVecIndex(ub.indices, static_cast<int32_t>(first), n);
        const uint32_t found = CompactExpertRoutes(ub.routes, ub.ids, ub.indices, ub.mask, expert, n);
        SyncFunc<HardEvent::V_S>();
        if constexpr (Store) {
            StoreRoutes(rows, ub.routes, firstRow + count, found);
        }
        count += found;
        SyncFunc<HardEvent::V_MTE2>();
    }
    return count;
}

__aicore__ inline uint32_t CountEarlierExperts(CompactScratch& ub, int32_t expert, uint32_t items)
{
    uint64_t count = 0;
    // A masked ID becomes UINT32_MAX. The unsigned comparison selects only valid, preceding experts.
    CompareScalar(ub.mask, ub.ids.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(expert), CMPMODE::LT, items);
    GatherMask(ub.indices, ub.ids, ub.mask.ReinterpretCast<uint32_t>(), true, items, {1, 1, 0, 0}, count);
    SyncFunc<HardEvent::V_S>();
    return static_cast<uint32_t>(count);
}

template <bool Masked>
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void InvertRows(__gm__ int32_t* rows, __gm__ int32_t* inverse,
                                                                __gm__ int32_t* ids, uint32_t active, uint32_t items,
                                                                uint32_t begin, uint32_t end)
{
    for (uint32_t i = begin + Simt::GetThreadIdx(); i < end; i += Simt::GetThreadNum()) {
        if constexpr (Masked) {
            // The unused last row is an in-bounds marker in the saved routing map.
            if (ids[i] == -1) inverse[i] = items - 1;
            if (i >= active) continue;
        }
        inverse[rows[i]] = i;
    }
}

}  // namespace Bf16Route

__aicore__ inline uint32_t InitBf16Routes(GM_ADDR idsAddr, GM_ADDR x, GM_ADDR sourceTokens, GM_ADDR routeIndices,
                                          GM_ADDR countsAddr, GM_ADDR rowsAddr, GM_ADDR inverseAddr,
                                          GM_ADDR countScratch, uint32_t items, uint32_t topK, uint32_t hidden,
                                          uint32_t experts, uint32_t core, uint32_t cores)
{
    using namespace AscendC;
    using namespace Bf16Route;
    const auto owned = SplitRouteExperts(experts, core, cores);
    auto* counts = reinterpret_cast<__gm__ int32_t*>(countsAddr);
    auto* rowPtr = reinterpret_cast<__gm__ int32_t*>(rowsAddr);
    auto* inverse = reinterpret_cast<__gm__ int32_t*>(inverseAddr);
    GlobalTensor<int32_t> ids, rows;
    ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idsAddr));
    rows.SetGlobalBuffer(rowPtr);
    {
        TPipe pipe;
        TBuf<> storage;
        pipe.InitBuffer(storage, 3 * kBatch * sizeof(int32_t) + kBatch / 8);
        auto data = storage.Get<int32_t>();
        CompactScratch scratch{data, data[kBatch], data[2 * kBatch], data[3 * kBatch].ReinterpretCast<uint8_t>()};
        uint32_t ownedRows = 0;
        for (int32_t e = owned.begin; e < owned.begin + owned.count; ++e) {
            const uint32_t count = ScanExpert<false>(scratch, ids, rows, e, items, 0);
            ownedRows += count;
            WriteGmByPassDCache(counts + e, static_cast<int32_t>(count));
        }
        // Each owner still has the complete ID tile when there is at most one expert per core.
        const bool prefixFromIds = experts <= cores && items <= kBatch;
        if (!prefixFromIds) SyncAll();
        uint32_t firstRow = 0;
        if (owned.count && owned.begin) {
            if (prefixFromIds)
                firstRow = CountEarlierExperts(scratch, owned.begin, items);
            else
                for (int32_t e = 0; e < owned.begin; ++e) firstRow += ReadGmByPassDCache(counts + e);
        }
        // The rank-prefix workspace is first consumed after input preparation.
        if (owned.count && owned.begin + owned.count == experts)
            WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(countScratch),
                                static_cast<int32_t>(firstRow + ownedRows));
        if (owned.count == 1 && items <= kBatch) {
            // The count pass already left this expert's complete, stable route list in UB.
            StoreRoutes(rows, scratch.routes, firstRow, ownedRows);
        } else {
            for (int32_t e = owned.begin; e < owned.begin + owned.count; ++e)
                firstRow += ScanExpert<true>(scratch, ids, rows, e, items, firstRow);
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        pipe.Destroy();
    }
    const uint32_t begin = (static_cast<uint64_t>(items) * core) / cores;
    const uint32_t end = (static_cast<uint64_t>(items) * (core + 1)) / cores;
    const uint32_t active = ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(countScratch));
    if (begin < end) {
        auto* inputIds = reinterpret_cast<__gm__ int32_t*>(idsAddr);
        if (active == items)
            Simt::VF_CALL<InvertRows<false>>(Simt::Dim3{256, 1, 1}, rowPtr, inverse, inputIds, active, items, begin,
                                             end);
        else
            Simt::VF_CALL<InvertRows<true>>(Simt::Dim3{256, 1, 1}, rowPtr, inverse, inputIds, active, items, begin,
                                            end);
    }
    TPipe pipe;
    TBuf<> storage;
    pipe.InitBuffer(storage, MegaMoeImpl::kCopyBufferBytes);
    PublishDispatchInput(x, sourceTokens, rowsAddr, routeIndices, items / topK, hidden, topK, core, cores,
                         storage.Get<uint8_t>(), items - active);
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
    return active;
}

}  // namespace MegaMoeImpl
