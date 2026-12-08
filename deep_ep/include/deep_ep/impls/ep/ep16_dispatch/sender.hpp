// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205 and 443c0696.
// 源 token 发送及配对卡中转；逐槽通知保护输入和输出的复用。
#pragma once
#include <deep_ep/impls/ep/ep16_dispatch/control.hpp>
namespace deep_ep::ep16_dispatch {
struct SenderIo {
    AscendC::LocalTensor<uint8_t> tokens;
    VectorEpoch* epoch;
    int32_t reuse[kLocalBatchTokens] = {}, loadReady[kLocalBatchTokens] = {};
    uint32_t pending = 0U;
    __aicore__ inline void BeginTokens()
    {
        for (uint32_t slot = 0U; slot < kLocalBatchTokens; ++slot) {
            reuse[slot] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
            loadReady[slot] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE3>();
        }
    }
    __aicore__ inline void Acquire(uint32_t slot)
    {
        // 首次初始化后只由MTE2覆盖payload；本槽最后一份输出完成后才允许搬入。
        if (pending & (1U << slot)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(reuse[slot]);
            pending &= ~(1U << slot);
        }
    }
    __aicore__ inline void Record(uint32_t slot)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(reuse[slot]);
        pending |= 1U << slot;
    }
    __aicore__ inline void FinishTokenLoads()
    {
        Sync<AscendC::HardEvent::MTE2_S>();
    }
    __aicore__ inline void FinishTokenWrites()
    {
        for (uint32_t slot = 0U; slot < kLocalBatchTokens; ++slot)
            if (pending & (1U << slot)) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(reuse[slot]);
        // MTE2消费完回执后，复用已被MTE3消费的通知0接回MTE3，不申请第9个同方向编号。
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[0]);
        Sync<AscendC::HardEvent::MTE3_S>();
        for (uint32_t slot = 0U; slot < kLocalBatchTokens; ++slot) {
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(reuse[slot]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);
        }
    }
    __aicore__ inline void InitializeToken(uint32_t offset)
    {
        const auto token = tokens[offset - kLocalTokenOffset];
        // 每轮每槽只初始化一次：权重后的padding和元数据区清零，所有fragment的flag持有本轮epoch。
        AscendC::Duplicate(token[kFlagOffset - kZeroPaddingBytes].ReinterpretCast<uint32_t>(), 0U,
                           kZeroPaddingBytes / 4U);
        for (uint32_t fragment = 0U; fragment < kLocalFragments; ++fragment) {
            epoch->Copy(token[LocalFragmentFlagOffset(fragment)].ReinterpretCast<uint32_t>(), kFlagBytes / 4U);
        }
    }
    __aicore__ inline void TokenInitReady(uint32_t)
    {
        Sync<AscendC::HardEvent::V_MTE2>();
    }
    __aicore__ inline void ReadTokenBlocks(uint64_t address, uint32_t offset, uint16_t blocks, uint32_t bytes,
                                           uint32_t dstStride, uint8_t rightPadding)
    {
        AscendC::GlobalTensor<uint8_t> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), uint32_t(blocks) * bytes);
        // GM连续、UB步长单位32 B；padding仅写UB，不扩大GM读取范围，不在每条搬运后等待。
        AscendC::DataCopyPad(tokens[offset - kLocalTokenOffset], source,
                             AscendC::DataCopyExtParams{blocks, bytes, 0U, dstStride, 0U},
                             AscendC::DataCopyPadExtParams<uint8_t>{rightPadding != 0U, 0U, rightPadding, 0U});
    }
    __aicore__ inline void TokenLoaded(uint32_t slot)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);
    }
    __aicore__ inline void WaitLoad(uint32_t slot)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);
    }
};
// 一个字段可跨多个 fragment；GM 连续，UB 每 480 B 跳过 32 B epoch。
template <class IO>
__aicore__ inline void ReadLocalField(IO& io, uint64_t address, uint32_t buffer, uint32_t logical, uint32_t bytes)
{
    while (bytes) {
        const uint32_t within = logical % kLocalFragmentPayloadBytes;
        const uint32_t full = within == 0U ? bytes / kLocalFragmentPayloadBytes : 0U;
        const uint32_t count = full ? full : 1U;
        const uint32_t n =
            full ? kLocalFragmentPayloadBytes
                 : (bytes < kLocalFragmentPayloadBytes - within ? bytes : kLocalFragmentPayloadBytes - within);
        const uint32_t padding = full ? 0U : uint32_t(Align(n, 32U)) - n;
        io.ReadTokenBlocks(address, buffer + LocalPayloadOffset(logical), uint16_t(count), n,
                           full ? kFlagBytes / 32U : 0U, uint8_t(padding));
        const uint32_t copied = count * n;
        address += copied;
        logical += copied;
        bytes -= copied;
    }
}
template <class IO>
__aicore__ inline void ReadLocalToken(IO& io, const LocalSenderLaunchArgs& args, uint32_t token, uint32_t buffer)
{
    ReadLocalField(io, args.hidden + uint64_t(token) * kHiddenBytes, buffer, 0U, kHiddenBytes);
    ReadLocalField(io, args.scales + uint64_t(token) * kScaleBytes, buffer, kScalesUbOffset, kScaleBytes);
    ReadLocalField(io, args.weights + uint64_t(token) * kWeightBytes, buffer, kWeightOffset, kWeightBytes);
}

constexpr uint32_t kSenderWorkspaceBytes = kLocalWorkspaceBytes;
constexpr uint32_t kSenderCountsOffset = kSenderMemory.counts;
constexpr uint32_t kSenderBitmapOffset = kSenderMemory.bitmap;
static_assert(kSenderCountsOffset + 384U * 4U <= kSenderBitmapOffset);
static_assert(kSenderBitmapOffset + 32U <= kLocalIndexOffset);
static_assert(kLocalIndexOffset + 1024U <= kLocalTokenOffset);

// These value helpers are also compiled by the host contract test.

// Six independent 64-expert bins use the production CountSource histogram
// pattern. Inactive tail lanes and experts outside a bin map to ignored bin255.
__aicore__ inline void SeedSenderCounts(const AscendC::LocalTensor<uint32_t>& routes,
                                        const AscendC::LocalTensor<uint32_t>& seen, uint32_t firstToken)
{
    auto* input = reinterpret_cast<__ubuf__ uint32_t*>(routes.GetPhyAddr());
    auto* output = reinterpret_cast<__ubuf__ uint32_t*>(seen.GetPhyAddr());
    const uint32_t end = firstToken * 8U;
    for (uint32_t block = 0U; block < 6U; ++block) {
        const uint32_t lo = block * 64U;
        __VEC_SCOPE__
        {
            namespace R = AscendC::MicroAPI;
            auto all = R::CreateMask<uint32_t>();
            R::RegTensor<uint32_t> expert, local, invalid, counts;
            R::RegTensor<int32_t> indices;
            R::RegTensor<uint16_t> histogram, packed16;
            R::RegTensor<uint8_t> packed8;
            R::MaskReg active, lower, upper, match;
            R::Arange(indices, 0);
            auto& lane = reinterpret_cast<R::RegTensor<uint32_t>&>(indices);
            uint32_t n = 64U;
            auto packedMask = R::UpdateMask<uint8_t>(n);
            R::Duplicate(histogram, uint16_t(0));
            R::Duplicate(invalid, 255U);
            for (uint16_t base = 0U; base < end; base += 64U) {
                R::DataCopy(expert, input + base);
                R::Compares<uint32_t, AscendC::CMPMODE::LT>(active, lane, end - base, all);
                R::Compares<uint32_t, AscendC::CMPMODE::GE>(lower, expert, lo, active);
                R::Compares<uint32_t, AscendC::CMPMODE::LT>(upper, expert, lo + 64U, active);
                R::And(match, lower, upper, all);
                R::Adds(local, expert, 0U - lo, all);
                R::Select(local, local, invalid, match);
                R::Pack(packed16, local);
                R::Pack(packed8, packed16);
                R::Histograms<uint8_t, uint16_t, R::HistogramsBinType::BIN0, R::HistogramsType::FREQUENCY>(
                    histogram, packed8, packedMask);
            }
            R::UnPack(counts, histogram);
            R::DataCopy(output + lo, counts, all);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}
template <class Routes>
__aicore__ inline bool HasUniqueExperts(const Routes& routes, uint32_t firstToken, uint32_t count)
{
    for (uint32_t token = firstToken; token < firstToken + count; ++token)
        for (uint32_t k = 0U; k < 8U; ++k) {
            const uint32_t expert = routes.GetValue(token * 8U + k);
            if (expert >= 384U) continue;
            for (uint32_t j = 0U; j < k; ++j)
                if (routes.GetValue(token * 8U + j) == expert) return false;
        }
    return true;
}

__aicore__ inline void SendPackets(const LocalSenderLaunchArgs& args, uint32_t core, const BankLayout& mem,
                                   const AscendC::LocalTensor<uint8_t>& w, VectorEpoch& epoch)
{
    const auto segment = Ep16TokenSegment(args.bs, core);
    const auto routes = w.ReinterpretCast<uint32_t>();
    const auto seen = w[kSenderCountsOffset].ReinterpretCast<uint32_t>();
    const auto* bases = reinterpret_cast<const __gm__ uint64_t*>(args.recvBases);
    const uint32_t paired = args.rank ^ kRelayPairedRankBit;
    ReadRoutes(args.expertIds, w, args.bs);
    // Group4 identifies one row per expert occurrence; duplicate experts are invalid input.
    EP_DEVICE_ASSERT(HasUniqueExperts(routes, segment.first, segment.count));
    Sync<AscendC::HardEvent::S_V>();
    SeedSenderCounts(routes, seen, segment.first);
    Sync<AscendC::HardEvent::V_S>();
    SenderIo io{w[kLocalTokenOffset], &epoch};
    io.BeginTokens();
    // Initialize each reusable slot once for this epoch. Acquire protects all
    // subsequent Scalar/MTE2 overwrites while batches larger than eight wrap.
    for (uint32_t slot = 0U; slot < segment.count && slot < kLocalBatchTokens; ++slot)
        io.InitializeToken(kLocalTokenOffset + slot * kLocalSlotBytes);
    Sync<AscendC::HardEvent::V_S>();
    const uint64_t local = bases[args.rank];
    const uint64_t countFrame = local + mem.countRecv + uint64_t(paired) * 512U;
    bool bitmapAttempted = false, bitmapReady = false;
    uint32_t nextSlot = 0U;
    for (uint32_t token = segment.first; token < segment.first + segment.count; ++token) {
        uint32_t header[9], direct[8], directCount = 0U;
        uint32_t trailerExperts[8];
        bool fits = false;
        {
            for (uint32_t i = 0U; i < 9U; ++i) header[i] = 0U;
            fits = true;
            for (uint32_t k = 0U; k < 8U; ++k) {
                const uint32_t expert = routes.GetValue(token * 8U + k);
                if (expert >= 384U) {
                    trailerExperts[k] = wire::kInvalidExpertId;
                    continue;
                }
                trailerExperts[k] = expert;
                const uint32_t q = seen.GetValue(expert), dest = expert / 24U;
                if (q >= args.bs) {
                    fits = false;
                    break;
                }
                seen.SetValue(expert, q + 1U);
                const uint32_t descriptor = wire::Descriptor(args.bs, dest, expert % 24U, args.rank, q);
                if (wire::TwoHop(args.rank, dest))
                    header[1U + header[0]++] = descriptor;
                else
                    direct[directCount++] = descriptor;
            }
        }
        EP_DEVICE_ASSERT(fits);
        if (!header[0] && !directCount) continue;
        const uint32_t slot = nextSlot++ % kLocalBatchTokens, offset = kLocalTokenOffset + slot * kLocalSlotBytes;
        io.Acquire(slot);
        // Acquire has retired this slot before its new header or payload is written.
        if (header[0]) {
            const auto tail = w[offset + wire::kHeaderPhysical].ReinterpretCast<uint32_t>();
            for (uint32_t word = 0U; word < 9U; ++word) tail.SetValue(word, header[word]);
        }
        {
            // Write all 8 IdentityTrailer u32 words directly without struct pointer type-punning (TBAA-safe).
            const auto trailerWords = w[offset + wire::kIdentityTrailerPhysical].ReinterpretCast<uint32_t>();
            trailerWords.SetValue(0U, token);
            trailerWords.SetValue(1U, trailerExperts[0] | (trailerExperts[1] << 16U));
            trailerWords.SetValue(2U, trailerExperts[2] | (trailerExperts[3] << 16U));
            trailerWords.SetValue(3U, trailerExperts[4] | (trailerExperts[5] << 16U));
            trailerWords.SetValue(4U, trailerExperts[6] | (trailerExperts[7] << 16U));
            trailerWords.SetValue(5U, args.rank);
            trailerWords.SetValue(6U, wire::kCombineMetaVersion);
            trailerWords.SetValue(7U, 0U);
        }
        io.TokenInitReady(slot);
        ReadLocalToken(io, args, token, offset);
        io.TokenLoaded(slot);
        io.WaitLoad(slot);
        {
            // IdentityTrailer is written by Scalar for every emitted token, including direct-only tokens.
            Sync<AscendC::HardEvent::S_MTE3>();
        }
        for (uint32_t k = 0U; k < directCount; ++k) {
            const uint32_t descriptor = direct[k];
            CopyOutGm(bases[descriptor & 15U] + mem.recv + uint64_t(descriptor >> 4U) * kLocalSlotBytes, w[offset],
                      kLocalSlotBytes);
        }
        if (header[0])
            CopyOutGm(bases[paired] + mem.mirror + uint64_t(token) * kLocalSlotBytes, w[offset], kLocalSlotBytes);
        io.Record(slot);
        // One nonblocking probe after the first submitted packet. A miss never
        // waits for count publication or delays later source packets on that wait.
        if (!bitmapAttempted) {
            bitmapAttempted = true;
            if (TryPacketFlags(countFrame, 1U, w[kLocalIndexOffset], epoch)) {
                ReadGm(countFrame + 96U, w[kSenderBitmapOffset], args.bs > 256U ? wire::kMirrorBitmapBytes : 32U);
                bitmapReady = true;
            }
        }
    }
    if (!bitmapReady) {
        WaitPacketFlags(countFrame, 1U, w[kLocalIndexOffset], epoch);
        ReadGm(countFrame + 96U, w[kSenderBitmapOffset], args.bs > 256U ? wire::kMirrorBitmapBytes : 32U);
    }
    const auto bitmap = w[kSenderBitmapOffset].ReinterpretCast<uint32_t>();
    for (uint32_t token = segment.first; token < segment.first + segment.count; ++token) {
        if (!(bitmap.GetValue(token / 32U) & (1U << (token % 32U)))) continue;
        const uint64_t mirror = local + mem.mirror + uint64_t(token) * kLocalSlotBytes;
        WaitPacketFlags(mirror, kLocalFragments, w[kLocalIndexOffset], epoch);
        const uint32_t slot = nextSlot++ % kLocalBatchTokens, offset = kLocalTokenOffset + slot * kLocalSlotBytes;
        io.Acquire(slot);
        CopyInGm(mirror, w[offset], kLocalSlotBytes);
        io.TokenLoaded(slot);
        io.WaitLoad(slot);
        // Payload notification is consumed on MTE3; Scalar header reads require
        // this separate dependency. First candidate uses a ready batch of one.
        Sync<AscendC::HardEvent::MTE2_S>();
        const auto header = w[offset + wire::kHeaderPhysical].ReinterpretCast<uint32_t>();
        const uint32_t relay = header.GetValue(0);
        EP_DEVICE_ASSERT(relay > 0U && relay <= 8U);
        for (uint32_t k = 0U; k < relay; ++k) {
            const uint32_t descriptor = header.GetValue(1U + k);
            EP_DEVICE_ASSERT((descriptor >> 4U) < 24U * 16U * args.bs);
            CopyOutGm(bases[descriptor & 15U] + mem.recv + uint64_t(descriptor >> 4U) * kLocalSlotBytes, w[offset],
                      kLocalSlotBytes);
        }
        io.Record(slot);
    }
    io.FinishTokenLoads();
    io.FinishTokenWrites();
}

}  // namespace deep_ep::ep16_dispatch
