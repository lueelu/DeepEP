// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205 and 443c0696.
// 接收规划、flags 扫描和 PUT1 行表输出。
#pragma once
#include <deep_ep/impls/ep/ep16_dispatch/control.hpp>
namespace deep_ep::ep16_dispatch {
template <bool Dedup>
struct ReceiverIo {
    AscendC::LocalTensor<uint8_t> workspace;
    AscendC::TPipe* pipe;
    DispatchContext* ctx;
    int32_t ids[kReceiverGroups] = {};
    uint32_t pending = 0U;
    int32_t relayReuse[2] = {};
    uint32_t relayPending = 0U, relayParity = 0U;
    int32_t loadReady[kReceiverLoadChannels] = {}, sampleReady = -1;
    __aicore__ inline void Init()
    {
        for (uint32_t group = 0U; group < kReceiverGroups; ++group)
            ids[group] = pipe->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
    }
    __aicore__ inline void BeginTokens()
    {
        if constexpr (Dedup)
            for (uint32_t p = 0U; p < 2U; ++p)
                relayReuse[p] = pipe->AllocEventID<AscendC::HardEvent::MTE3_S>();
        sampleReady = pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
        for (uint32_t channel = 0U; channel < kReceiverLoadChannels; ++channel) {
            loadReady[channel] = pipe->AllocEventID<AscendC::HardEvent::MTE2_MTE3>();
        }
    }
    __aicore__ inline void SampleToVector()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(sampleReady);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(sampleReady);
    }
    __aicore__ inline void VectorToMte2()
    {
        Sync<AscendC::HardEvent::V_MTE2>();
    }
    __aicore__ inline void Sample(uint64_t address, uint32_t offset)
    {
        AscendC::GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address + 480U), kSlotBytes - 480U);
        AscendC::DataCopyPad(workspace[offset], gm,
                             AscendC::DataCopyExtParams{uint16_t(kLocalFragments), 32U, 480U, 0U, 0U},
                             AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
    }
    __aicore__ inline void Acquire(uint32_t group)
    {
        const uint32_t bit = 1U << group;
        // 覆盖UB组或复用其输入事件前等待本组搬出；其他组不排空，短批也按整组回收。
        if (pending & bit) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ids[group]);
            pending &= ~bit;
        }
    }
    __aicore__ inline void Load(uint64_t address, uint32_t offset, uint32_t channel)
    {
        AscendC::GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), kSlotBytes);
        // 每512 B读480 B，去掉epoch后按实际packet长度在UB紧排。
        AscendC::DataCopyPad(workspace[offset], gm,
                             AscendC::DataCopyExtParams{uint16_t(kLocalFragments), 480U, 32U, 0U, 0U},
                             AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[channel]);
    }
    __aicore__ inline void WaitLoad(uint32_t channel)
    {
        // LL payload has no Vector consumer after identity preparation is disabled.
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[channel]);
    }
    __aicore__ inline void OutputRow(uint32_t offset, uint32_t row)
    {
        // WaitLoad 已将 payload 的 MTE2 完成连接到 MTE3；原始数据没有 Vector 消费者。
        const auto token = workspace[offset];
        CopyOutGm(uint64_t(ctx->expand_x) + uint64_t(row) * kHiddenBytes, token, kHiddenBytes);
        CopyOutGm(uint64_t(ctx->dynamic_scales) + uint64_t(row) * kScaleBytes, token[kScalesUbOffset], kScaleBytes);
    }
    __aicore__ inline void Record(uint32_t group)
    {
        // 完成通知位于整组DMA之后，下一次覆盖组中任意槽前消费。
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ids[group]);
        pending |= 1U << group;
    }
    __aicore__ inline void Flush()
    {
        Sync<AscendC::HardEvent::MTE3_S>();
    }
    __aicore__ inline void Finish()
    {
        if constexpr (Dedup) {
            for (uint32_t p = 0U; p < 2U; ++p) {
                if (relayPending & (1U << p))
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(relayReuse[p]);
                pipe->ReleaseEventID<AscendC::HardEvent::MTE3_S>(relayReuse[p]);
            }
            relayPending = 0U;
        }
        // Release owned MTE3_S IDs before Flush uses FetchEventID in this direction.
        for (uint32_t group = 0U; group < kReceiverGroups; ++group)
            if (pending & (1U << group)) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ids[group]);
        // 全部组完成经MTE2连接到MTE3_S；组DMA完成也保证其输入通知已被Vector消费。
        // Reuse an owned event: all eight MTE2_MTE3 IDs are allocated above.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[0]);
        Flush();
        pending = 0U;
        for (uint32_t group = 0U; group < kReceiverGroups; ++group)
            pipe->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(ids[group]);
        for (uint32_t channel = 0U; channel < kReceiverLoadChannels; ++channel) {
            pipe->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(loadReady[channel]);
        }
        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(sampleReady);
    }
};
namespace prefix_scan {
template <uint16_t Step>
struct InclusiveScan64 {
    __simd_callee__ inline static void Run(AscendC::MicroAPI::RegTensor<uint32_t>& value,
                                           AscendC::MicroAPI::RegTensor<int32_t>& lane,
                                           AscendC::MicroAPI::RegTensor<uint32_t>& wrap,
                                           AscendC::MicroAPI::RegTensor<uint32_t>& zero,
                                           AscendC::MicroAPI::MaskReg& all)
    {
        namespace R = AscendC::MicroAPI;
        R::RegTensor<uint32_t> index, shifted;
        R::MaskReg active;
        R::Adds(index, reinterpret_cast<R::RegTensor<uint32_t>&>(lane), 64U - Step, all);
        R::And(index, index, wrap, all);
        R::Gather(shifted, value, index);
        R::Compares<int32_t, AscendC::CMPMODE::GE>(active, lane, int32_t(Step), all);
        R::Select(shifted, shifted, zero, active);
        R::Add(value, value, shifted, all);
        InclusiveScan64<Step * 2U>::Run(value, lane, wrap, zero, all);
    }
};
template <>
struct InclusiveScan64<64U> {
    __simd_callee__ inline static void Run(AscendC::MicroAPI::RegTensor<uint32_t>&,
                                           AscendC::MicroAPI::RegTensor<int32_t>&,
                                           AscendC::MicroAPI::RegTensor<uint32_t>&,
                                           AscendC::MicroAPI::RegTensor<uint32_t>&, AscendC::MicroAPI::MaskReg&)
    {
    }
};
}  // namespace prefix_scan
// snapshot[source][128 words]: first24 are counts; padding/epoch are not counted.
__aicore__ inline void BuildExpertPrefixes(const AscendC::LocalTensor<uint8_t>& snapshot,
                                           const AscendC::LocalTensor<uint8_t>& destination)
{
    auto* input = reinterpret_cast<__ubuf__ uint32_t*>(snapshot.GetPhyAddr());
    auto* output = reinterpret_cast<__ubuf__ uint32_t*>(destination.GetPhyAddr());
    __VEC_SCOPE__
    {
        namespace R = AscendC::MicroAPI;
        auto all = R::CreateMask<uint32_t>();
        R::RegTensor<int32_t> lane;
        R::Arange(lane, 0);
        R::RegTensor<uint32_t> position, source, expert, index, count, scan, sum, broadcast, carry, wrap, zero,
            sourceMask;
        R::Duplicate(carry, 0U);
        R::Duplicate(wrap, 63U);
        R::Duplicate(zero, 0U);
        R::Duplicate(sourceMask, 15U);
        for (uint16_t batch = 0U; batch < 6U; ++batch) {
            R::Adds(position, reinterpret_cast<R::RegTensor<uint32_t>&>(lane), batch * 64U, all);
            R::And(source, position, sourceMask, all);
            R::ShiftRights(expert, position, int16_t(4), all);
            R::ShiftLefts(index, source, int16_t(7), all);
            R::Add(index, index, expert, all);
            R::DataCopyGather(count, input, index, all);
            scan = count;
            prefix_scan::InclusiveScan64<1U>::Run(scan, lane, wrap, zero, all);
            R::Add(scan, scan, carry, all);
            R::DataCopy(output + batch * 64U, scan, all);
            R::ReduceSum(sum, count, all);
            R::Duplicate(broadcast, sum, all);
            R::Add(carry, carry, broadcast, all);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}
// Nine upper-bound steps cover384 entries; valid rows are strictly below prefix[383].
// Empty experts/sources produce repeated prefix values and are skipped by >row.
__aicore__ inline void BuildReceiveSlots(const AscendC::LocalTensor<uint8_t>& prefix,
                                         const AscendC::LocalTensor<uint8_t>& destination, uint32_t begin,
                                         uint32_t tasks, uint32_t bs)
{
    auto* input = reinterpret_cast<__ubuf__ uint32_t*>(prefix.GetPhyAddr());
    auto* output = reinterpret_cast<__ubuf__ uint32_t*>(destination.GetPhyAddr());
    __VEC_SCOPE__
    {
        namespace R = AscendC::MicroAPI;
        auto all = R::CreateMask<uint32_t>();
        R::RegTensor<int32_t> lane;
        R::Arange(lane, 0);
        R::RegTensor<uint32_t> row, lower, upper, middle, value, next, prior, index, zero, slot;
        R::MaskReg active, takeUpper, hasPrevious;
        R::Duplicate(zero, 0U);
        for (uint16_t batch = 0U; batch < (tasks + 63U) / 64U; ++batch) {
            const uint32_t left = tasks - batch * 64U, n = left < 64U ? left : 64U;
            R::Compares<int32_t, AscendC::CMPMODE::LT>(active, lane, int32_t(n), all);
            R::Adds(row, reinterpret_cast<R::RegTensor<uint32_t>&>(lane), begin + batch * 64U, all);
            R::Duplicate(lower, 0U);
            R::Duplicate(upper, 384U);
            for (uint16_t step = 0U; step < 9U; ++step) {
                R::Add(middle, lower, upper, all);
                R::ShiftRights(middle, middle, int16_t(1), all);
                R::DataCopyGather(value, input, middle, active);
                R::Compare<uint32_t, AscendC::CMPMODE::LT>(takeUpper, row, value, active);
                R::Adds(next, middle, 1U, all);
                R::Select(upper, middle, upper, takeUpper);
                R::Select(lower, lower, next, takeUpper);
            }
            R::Compares<uint32_t, AscendC::CMPMODE::GE>(hasPrevious, lower, 1U, active);
            R::Adds(index, lower, UINT32_MAX, all);
            R::Select(index, index, zero, hasPrevious);
            R::DataCopyGather(prior, input, index, active);
            R::Select(prior, prior, zero, hasPrevious);
            R::Sub(slot, row, prior, active);
            R::Muls(index, lower, bs, active);
            R::Add(slot, slot, index, active);
            R::DataCopy(output + batch * 64U, slot, active);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}
struct ReceiverRange {
    uint32_t begin, tasks;
    __aicore__ constexpr ReceiverRange(uint32_t total, uint32_t receiver)
        : begin(total * receiver / 32U), tasks(total * (receiver + 1U) / 32U - begin)
    {
    }
};

constexpr uint32_t kReceiverWorkspaceBytes = ReceiverWorkspace::bytes;
template <bool Dedup>
struct Receiver {
    ReceiverIo<Dedup>& io;
    AscendC::LocalTensor<uint8_t> w;
    VectorEpoch& epoch;
    uint64_t recv;
    uint32_t localRank = 0U, bs = 0U, beginRow = 0U;
    uint32_t pendingOffset = ReceiverWorkspace::pending, nextOffset = ReceiverWorkspace::nextPending;
    uint32_t slotTask[kReceiverSlots] = {};
    using L = ReceiverWorkspace;
    __aicore__ inline void InitPending(uint32_t tasks)
    {
        const auto p = w[pendingOffset].ReinterpretCast<uint32_t>();
        for (uint32_t i = 0U; i < tasks; ++i) p.SetValue(i, i);
    }
    __aicore__ inline uint32_t TaskSlot(uint32_t i)
    {
        return w[L::taskSlots].ReinterpretCast<uint32_t>().GetValue(i);
    }
    __aicore__ inline uint32_t Pending(uint32_t i)
    {
        return w[pendingOffset].ReinterpretCast<uint32_t>().GetValue(i);
    }
    __aicore__ inline void Retain(uint32_t i, uint32_t task)
    {
        w[nextOffset].ReinterpretCast<uint32_t>().SetValue(i, task);
    }
    __aicore__ inline void SwapPending()
    {
        const uint32_t old = pendingOffset;
        pendingOffset = nextOffset;
        nextOffset = old;
    }
    __aicore__ inline uint64_t Address(uint32_t taskSlot) const
    {
        return recv + uint64_t(taskSlot) * kSlotBytes;
    }
    __aicore__ inline uint64_t Check(const uint32_t* taskSlots, uint32_t count)
    {
        if constexpr (kLocalFragments != 8U) {
            for (uint32_t i = 0U; i < count; ++i)
                AscendC::Duplicate(w[L::flags + i * L::flagStride].ReinterpretCast<uint32_t>(), 0U, L::flagStride / 4U);
        }
        io.VectorToMte2();
        for (uint32_t i = 0U; i < count; ++i) io.Sample(Address(taskSlots[i]), L::flags + i * L::flagStride);
        io.SampleToVector();
        if constexpr (kLocalFragments == 8U) {
            const auto mask = w[L::mask];
            const auto flags = w[L::flags].ReinterpretCast<uint32_t>();
            const auto words = w[L::flagWords].ReinterpretCast<uint32_t>();
            epoch.Match(mask, flags, 512U);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(words, mask, AscendC::RoundMode::CAST_NONE, 64U);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compares(w[L::flagMask], words, uint32_t(255), AscendC::CMPMODE::EQ, 64U);
            Sync<AscendC::HardEvent::V_S>();
            return w[L::flagMask].ReinterpretCast<uint64_t>().GetValue(0U);
        } else {
            for (uint32_t i = 0U; i < count; ++i)
                epoch.Match(w[L::mask + i * L::maskStride], w[L::flags + i * L::flagStride].ReinterpretCast<uint32_t>(),
                            L::flagStride / 4U);
            Sync<AscendC::HardEvent::V_S>();
            uint64_t ready = 0U;
            for (uint32_t i = 0U; i < count; ++i) {
                bool complete = true;
                for (uint32_t fragment = 0U; fragment < kLocalFragments; ++fragment)
                    complete = complete && w[L::mask + i * L::maskStride].GetValue(fragment) == 255U;
                if (complete) ready |= uint64_t(255U) << (i * 8U);
            }
            return ready;
        }
    }
    __aicore__ inline void Acquire(uint32_t slot)
    {
        io.Acquire(slot);
    }
    __aicore__ inline void LoadTask(uint32_t taskSlot, uint32_t slot)
    {
        slotTask[slot] = taskSlot;
        io.Load(Address(taskSlot), slot * kSlotBytes, slot);
    }
    __aicore__ inline void WaitLoad(uint32_t slot)
    {
        io.WaitLoad(slot);
    }
    __aicore__ inline void OutputRow(uint32_t slot, uint32_t row)
    {
        io.OutputRow(slot * kSlotBytes, row);
    }
    __aicore__ inline void DecodeRowMetaBatch(const uint32_t* readySlots, const uint32_t* readyRows,
                                              const uint32_t* readyTasks, uint32_t readyCount)
    {
        // One wave MTE2_S wait for up to 8 disjoint UB slots, overlapped while MTE3 drains payload output to GM.
        Sync<AscendC::HardEvent::MTE2_S>();
        uint32_t firstHopRows[8], firstHopCount = 0U;
        const uint32_t parity = io.relayParity;
        for (uint32_t j = 0U; j < readyCount; ++j) {
            const uint32_t slot = readySlots[j], row = readyRows[j], taskSlot = readyTasks[j];
            const uint32_t bucket = taskSlot / bs;
            const uint32_t localExpert = bucket / 16U;
            const uint32_t source = bucket % 16U;
            const uint32_t expert = localRank * wire::kExpertsPerRankEp16 + localExpert;
            const auto trailerSrc = w[slot * kSlotBytes + wire::kIdentityTrailerUbOffset].ReinterpretCast<uint32_t>();
            const auto weightSrc = w[slot * kSlotBytes + wire::kWeightsUbOffset].ReinterpretCast<uint32_t>();
            const uint32_t tokenId = trailerSrc.GetValue(0U);
            const uint32_t srcRank = trailerSrc.GetValue(5U);
            const uint32_t version = trailerSrc.GetValue(6U);
            EP_DEVICE_ASSERT(version == wire::kCombineMetaVersion && srcRank == source && tokenId < bs);
            uint32_t matchedK = wire::kTopKEp16;
            metadata::RowPlan groupPlan;
            for (uint32_t p = 0U; p < 4U; ++p) {
                const uint32_t pair = trailerSrc.GetValue(1U + p);
                if ((pair & 0xFFFFU) == expert) {
                    matchedK = 2U * p;
                }
                if ((pair >> 16U) == expert) {
                    matchedK = 2U * p + 1U;
                }
                // One scan serves both row association and the local 4P plan.
                for (uint32_t half = 0; half < 2U; ++half) {
                    const uint32_t e = half ? pair >> 16U : pair & 65535U;
                    const uint32_t k = p * 2U + half;
                    if (e >= 384U || (e / 24U >> 2U) != (localRank >> 2U)) continue;
                    metadata::IncludeRow(groupPlan, k, e / 24U);
                }
            }
            EP_DEVICE_ASSERT(matchedK < wire::kTopKEp16);
            const auto meta = metadata::BuildPutRowMeta(Dedup, localRank, bs, source, tokenId, matchedK, groupPlan);
            const uint32_t localIdx = row - beginRow;
            w[L::tokenTypes].ReinterpretCast<uint32_t>().SetValue(localIdx, meta.type);
            const auto dest = w[L::destIndex + localIdx * 12U].ReinterpretCast<uint32_t>();
            dest.SetValue(0U, meta.d0);
            dest.SetValue(1U, meta.d1);
            dest.SetValue(2U, meta.d2);
            if constexpr (Dedup) {
                if (meta.isFirstHop) {
                    if (firstHopCount == 0U && (io.relayPending & (1U << parity))) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(io.relayReuse[parity]);
                        io.relayPending &= ~(1U << parity);
                    }
                    uint32_t weights[8], packed[16];
                    for (uint32_t k = 0U; k < 8U; ++k) weights[k] = weightSrc.GetValue(k);
                    metadata::PackRelayWeights(packed, groupPlan.mask, weights);
                    const auto relay = w[L::relayStaging + parity * 512U + firstHopCount * 64U]
                                           .ReinterpretCast<uint32_t>();
                    for (uint32_t i = 0U; i < 16U; ++i) relay.SetValue(i, packed[i]);
                    firstHopRows[firstHopCount++] = row;
                }
            }
            io.Record(slot);
        }
        if constexpr (Dedup) {
            if (firstHopCount) {
                Sync<AscendC::HardEvent::S_MTE3>();
                for (uint32_t i = 0U; i < firstHopCount; ++i)
                    CopyOutGm(uint64_t(io.ctx->relay_read_index) + uint64_t(firstHopRows[i]) * 64U,
                              w[L::relayStaging + parity * 512U + i * 64U], 64U);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(io.relayReuse[parity]);
                io.relayPending |= 1U << parity;
                io.relayParity ^= 1U;
            }
        }
        // Release UB read ownership before the next batch's MTE2 loads can reuse any of these slots.
        Sync<AscendC::HardEvent::S_MTE2>();
    }
};
template <class IO>
__aicore__ inline void ReceiveReadyPackets(IO& io, uint32_t begin, uint32_t tasks)
{
    io.InitPending(tasks);
    uint32_t remaining = tasks, issued = 0U;
    while (remaining) {
        uint32_t waiting = 0U;
        for (uint32_t batch = 0U; batch < remaining; batch += 8U) {
            const uint32_t count = remaining - batch < 8U ? remaining - batch : 8U;
            uint32_t ids[8], slots[8];
            for (uint32_t i = 0U; i < count; ++i) {
                ids[i] = io.Pending(batch + i);
                slots[i] = io.TaskSlot(ids[i]);
            }
            const uint64_t flags = io.Check(slots, count);
            uint32_t readySlots[8], readyRows[8], readyTasks[8], readyCount = 0U;
            for (uint32_t i = 0U; i < count; ++i) {
                if (((flags >> (8U * i)) & 255U) != 255U) {
                    io.Retain(waiting++, ids[i]);
                    continue;
                }
                const uint32_t slot = issued % 8U;
                const uint32_t row = begin + ids[i];
                io.Acquire(slot);
                io.LoadTask(slots[i], slot);
                io.WaitLoad(slot);
                io.OutputRow(slot, row);
                readySlots[readyCount] = slot;
                readyRows[readyCount] = row;
                readyTasks[readyCount] = slots[i];
                ++readyCount;
                ++issued;
            }
            if (readyCount) io.DecodeRowMetaBatch(readySlots, readyRows, readyTasks, readyCount);
        }
        io.SwapPending();
        remaining = waiting;
    }
}
template <bool Dedup>
__aicore__ inline void ReceivePackets(DispatchContext& ctx, uint32_t core, const BankLayout& mem,
                                      const AscendC::LocalTensor<uint8_t>& w, VectorEpoch& epoch)
{
    using L = ReceiverWorkspace;
    WaitCounts(uint64_t(ctx.view.local_ptr()) + mem.countRecv, w, w[L::control], epoch);
    BuildExpertPrefixes(w, w[L::prefix]);
    Sync<AscendC::HardEvent::V_S>();
    const auto prefix = w[L::prefix].ReinterpretCast<uint32_t>();
    const uint32_t total = prefix.GetValue(383U);
    EP_DEVICE_ASSERT(total <= 16U * mem.bs * 8U);
    if (core == 24U) {
        const auto totals = w[L::totals].ReinterpretCast<int64_t>();
        uint32_t previous = 0U;
        for (uint32_t e = 0U; e < 24U; ++e) {
            const uint32_t inclusive = prefix.GetValue(e * 16U + 15U);
            totals.SetValue(e, int64_t(inclusive - previous));
            previous = inclusive;
        }
        WriteGm(uint64_t(ctx.send_counts), w[L::prefix], 1536U);
        WriteGm(uint64_t(ctx.expert_token_nums), w[L::totals], 192U);
    }
    const ReceiverRange range(total, core - 24U);
    BuildReceiveSlots(w[L::prefix], w[L::taskSlots], range.begin, range.tasks, mem.bs);
    Sync<AscendC::HardEvent::V_S>();
    epoch.ReleaseInput();
    ReceiverIo<Dedup> io{w, GetTPipePtr(), &ctx};
    io.Init();
    io.BeginTokens();
    Receiver<Dedup> payload{io, w, epoch, uint64_t(ctx.view.local_ptr()) + mem.recv, ctx.view.rank, mem.bs, range.begin};
    ReceiveReadyPackets(payload, range.begin, range.tasks);
    if (range.tasks > 0U) {
        Sync<AscendC::HardEvent::S_MTE3>();
        CopyOutGm(uint64_t(ctx.token_type) + uint64_t(range.begin) * 4U, w[L::tokenTypes], range.tasks * 4U);
        CopyOutGm(uint64_t(ctx.destination_index) + uint64_t(range.begin) * 12U, w[L::destIndex], range.tasks * 12U);
    }
    io.Finish();
}

}  // namespace deep_ep::ep16_dispatch
