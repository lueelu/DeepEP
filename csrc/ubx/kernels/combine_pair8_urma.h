// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>
#include <shmem.h>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include <ubx/kernels/combine_pair8_reduce.h>
#include <ubx/kernels/combine_payload_probe.h>
#include <ubx/kernels/dispatch_server_dedup_magic.h>
#include <c_api/reg_compute/compute/reg_arith.h>
#include <c_api/reg_compute/compute/reg_mask.h>
#include <c_api/reg_compute/load/loadalign.h>
#include <c_api/reg_compute/reg_convert.h>
#include <c_api/reg_compute/store/storealign.h>

namespace UbxCombine::Pair8Urma {
using namespace AscendC;

constexpr uint32_t kRowHidden = DEEPEP_PAIR8_ROW_HIDDEN;
constexpr uint32_t kHidden = PayloadProbe::tileWidth;
constexpr uint32_t kRowBytes = kHidden * 2U;
constexpr uint32_t kMaxTokens = deep_ep::kEp16MaxTokens;
constexpr uint32_t kSlots = 8U;
constexpr uint32_t kWaveTokens = 64U;
constexpr uint32_t kMaxWaves = (kMaxTokens + kWaveTokens - 1U) / kWaveTokens;
constexpr uint32_t kRanks = 16U;
constexpr uint32_t kCores = 56U;
constexpr uint32_t kReducers = 32U;
constexpr uint32_t kReadyReplicas = 16U;
constexpr uint32_t kLine = 32U;
constexpr uint32_t kUrmaBatch = 32U;
constexpr uint32_t kStageRingRows = 2048U;
constexpr uint32_t kMaxMatched = kMaxTokens * kSlots * 2U;
constexpr uint32_t kScanMaxPerReducer = 2048U;
constexpr uint32_t kScanCompactStride = 32U;
constexpr uint32_t kScanChunkRows = 256U;

// Complete URMA arena follows both MEM banks, before the single 4 MiB flag tail.
// Its internal ping-pong banks and control offsets are independent of MEM.
constexpr uint64_t kUrmaBase = deep_ep::kEp16CombineUrmaBase;
// Keep adjacent epochs disjoint even when successive calls change hidden size.
constexpr uint32_t kMaxRowBytes = Pair8Layout::maxTile * 2U;
constexpr uint64_t kDirectBankBytes = uint64_t(kMaxTokens) * kSlots * kMaxRowBytes;
constexpr uint64_t kRelayBankBytes = uint64_t(kMaxTokens) * kSlots * kMaxRowBytes;
constexpr uint64_t kStageBankBytes = uint64_t(kMaxTokens) * kMaxRowBytes;
constexpr uint64_t kRetBankBytes = uint64_t(kMaxTokens) * kMaxRowBytes;
constexpr uint64_t kExpertStageBankBytes = 7ULL * kStageRingRows * kMaxRowBytes;

constexpr uint64_t kDirectOffset = 0ULL;
constexpr uint64_t kRelayOffset = kDirectOffset + 2ULL * kDirectBankBytes;
constexpr uint64_t kStageOffset = kRelayOffset + 2ULL * kRelayBankBytes;
constexpr uint64_t kRetOffset = kStageOffset + 2ULL * kStageBankBytes;
constexpr uint64_t kExpertStageOffset = kRetOffset + 2ULL * kRetBankBytes;
// Fixed hidden-independent offsets so switching H (e.g. H=4096 <-> H=3840) on the same
// ElasticBuffer never overlaps data buffers with epoch/control/scan regions.
constexpr uint64_t kControlOffset = 480ULL << 20U;
constexpr uint64_t kScanDataOffset = 482ULL << 20U;
constexpr uint64_t kScanDataBankBytes = uint64_t(kRanks) * kReducers * kScanMaxPerReducer * sizeof(uint32_t);
constexpr uint64_t kScanCompactOffset = 492ULL << 20U;
constexpr uint64_t kScanCompactBankBytes = uint64_t(kRanks) * kReducers * kScanCompactStride * sizeof(uint32_t);
static_assert(kExpertStageOffset + 2ULL * kExpertStageBankBytes <= kControlOffset);
static_assert(kScanDataOffset + 2ULL * kScanDataBankBytes <= kScanCompactOffset);
static_assert(kScanCompactOffset + 2ULL * kScanCompactBankBytes <= Pair8Layout::dafStageOffset);

constexpr uint64_t kEpochCtrl = 0ULL;
constexpr uint64_t kEpochSrcCtrl = 4096ULL;
constexpr uint64_t kCreditCtrl = 8192ULL;
constexpr uint64_t kConsumerDoneCtrl = 16384ULL;
constexpr uint64_t kWaveRelayCtrl = 32768ULL;
constexpr uint64_t kWaveDirectCtrl = 65536ULL;
constexpr uint64_t kWaveStage1Ctrl = 98304ULL;
constexpr uint64_t kPartialDoneCtrl = 114688ULL;
constexpr uint64_t kPartialWaveReadyCtrl = 163840ULL;
constexpr uint64_t kWaveRelayReadyCtrl = 196608ULL;
constexpr uint64_t kWaveDirectReadyCtrl = 229376ULL;
constexpr uint64_t kWaveStage1ReadyCtrl = 262144ULL;
constexpr uint64_t kStageReadyCtrl = 294912ULL;
constexpr uint64_t kScanMetaCtrl = 327680ULL;
constexpr uint64_t kStageW0ProgCtrl = 339968ULL;

constexpr uint32_t kUbBytes = 128U * 1024U;

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
inline constexpr aclshmemx_udma_op_config_t kRoDefer{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kRoSubmit{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kSoSubmit{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_SO};
#endif

__simd_vf__ inline void WeightedAdd(__ubuf__ float* dst, __ubuf__ Pair8Reduce::Element* src, float weight)
{
    const auto mask = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < kHidden / 64U; ++i) {
        Pair8Reduce::VectorElement packed;
        vector_float x, sum, product, result;
        asc_loadalign_unpack(packed, src + 64U * i);
        Pair8Reduce::ToFloat(x, packed, mask);
        asc_loadalign(sum, dst + 64U * i);
        asc_mul_scalar(product, x, weight, mask);
        asc_add(result, sum, product, mask);
        asc_storealign(dst + 64U * i, result, mask);
    }
}

template <class T>
__aicore__ inline GlobalTensor<T> Gm(uint64_t address, bool bypassL2 = true)
{
    GlobalTensor<T> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
    if (bypassL2) t.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    return t;
}

template <HardEvent E>
__aicore__ inline void Fence(event_t ev = EVENT_ID6)
{
    SetFlag<E>(ev);
    WaitFlag<E>(ev);
}

template <class T>
__aicore__ inline void ReadGm(LocalTensor<T> dst, uint64_t src, uint32_t bytes, bool bypassL2 = true)
{
    Fence<HardEvent::S_MTE2>(EVENT_ID6);
    DataCopy(dst, Gm<T>(src, bypassL2), bytes / sizeof(T));
    Fence<HardEvent::MTE2_S>(EVENT_ID6);
}

__aicore__ inline void WriteMarker(LocalTensor<uint64_t> scratch, uint64_t dst, uint64_t epoch)
{
    for (uint32_t i = 0; i < 4U; ++i) scratch.SetValue(i, epoch);
    Fence<HardEvent::S_MTE3>(EVENT_ID6);
    DataCopy(Gm<uint64_t>(dst, true), scratch, 4U);
    Fence<HardEvent::MTE3_S>(EVENT_ID6);
}

class UrmaBatch {
public:
    __aicore__ inline void Init(uint64_t base, uint32_t rank, uint32_t core, uint32_t qp, LocalTensor<uint8_t> scratch)
    {
        base_ = base;
        rank_ = rank;
        core_ = core;
        qp_ = qp;
        scratch_ = scratch;
    }
    __aicore__ inline void EnqueuePut(uint32_t peer, uint64_t offset, uint64_t source, uint32_t bytes)
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        if (peer >= kRanks || peer == rank_) { Trap(); return; }
        if (held_ && peer != peer_) FlushBatch();
        if (held_) PostDefer();
        peer_ = peer;
        offset_ = offset;
        source_ = source;
        bytes_ = bytes;
        held_ = true;
        if (state_.pending_count + 1U == kUrmaBatch) FlushBatch();
#endif
    }
    __aicore__ inline void FlushBatch()
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        if (!held_) return;
        PostSubmit();
        used_[peer_] = true;
        held_ = false;
#endif
    }
    __aicore__ inline void PublishWave(uint32_t peer, uint64_t offset)
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        FlushBatch();
        aclshmemx_udma_qp_put_nbi<uint64_t, PIPE_MTE3, kSoSubmit>(
            reinterpret_cast<__gm__ uint64_t*>(base_ + offset),
            reinterpret_cast<__gm__ uint64_t*>(base_ + kControlOffset + kEpochSrcCtrl + uint64_t(core_) * kLine),
            reinterpret_cast<__ubuf__ uint64_t*>(scratch_.GetPhyAddr()),
            1U, peer, qp_, EVENT_ID5);
        used_[peer] = true;
#endif
    }
    __aicore__ inline void QuietAll()
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        FlushBatch();
        for (uint32_t p = 0; p < kRanks; ++p) {
            if (used_[p]) {
                aclshmemx_udma_qp_quiet(p, qp_);
                used_[p] = false;
            }
        }
#endif
    }
private:
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
    __aicore__ inline void PostDefer()
    {
        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kRoDefer>(
            reinterpret_cast<__gm__ uint8_t*>(base_ + offset_),
            reinterpret_cast<__gm__ uint8_t*>(source_),
            reinterpret_cast<__ubuf__ uint8_t*>(scratch_.GetPhyAddr()),
            bytes_, peer_, qp_, EVENT_ID5, aclshmemx_defer_t(state_));
    }
    __aicore__ inline void PostSubmit()
    {
        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kRoSubmit>(
            reinterpret_cast<__gm__ uint8_t*>(base_ + offset_),
            reinterpret_cast<__gm__ uint8_t*>(source_),
            reinterpret_cast<__ubuf__ uint8_t*>(scratch_.GetPhyAddr()),
            bytes_, peer_, qp_, EVENT_ID5, aclshmemx_submit_t(state_));
    }
    aclshmemx_submit_state_t state_{};
#endif
    uint64_t base_ = 0ULL;
    uint32_t rank_ = 0U, core_ = 0U, qp_ = 0U;
    uint32_t peer_ = 0U, bytes_ = 0U;
    uint64_t offset_ = 0ULL, source_ = 0ULL;
    bool held_ = false;
    bool used_[kRanks]{};
    LocalTensor<uint8_t> scratch_;
};

class Kernel {
    // Shared control UB offsets (for senders / stagers / coordinator)
    static constexpr uint32_t kMarkerUb = 0U;
    static constexpr uint32_t kEpochMarkerUb = 32U;
    static constexpr uint32_t kStatusUb = 64U;                  // up to 2048 B
    static constexpr uint32_t kWqeScratchUb = 2560U;            // 2048 B (32 * 64), 512B-aligned
    static constexpr uint32_t kPayloadUb = 4608U;               // 2 ping-pong banks * 4 * kRowBytes (<= 65536 B)
    static constexpr uint32_t kRouteTileUb = 70144U;            // 512 * 12 = 6144 B
    static constexpr uint32_t kMatchedUb = 76288U;              // 8192 * 4 = 32768 B
    static constexpr uint32_t kNextUb = 109056U;                // 8192 * 2 = 16384 B
    static constexpr uint32_t kStage1PlanUb = 4608U;            // 32 * 64 = 2048 B
    static_assert(kNextUb + kMaxMatched * 2U <= kUbBytes);

    // Reducer UB offsets (disjoint from sender layout, fits in 128 KiB)
    static constexpr uint32_t kRedAccumUb = 0U;                 // kHidden * 4 (<= 16384 B)
    static constexpr uint32_t kRedInputsUb = kHidden * 4U;      // 2 * kHidden * 2 (<= 16384 B)
    static constexpr uint32_t kRedOutUb = kRedInputsUb + 2U * kRowBytes; // kRowBytes (<= 8192 B)
    static constexpr uint32_t kRedPlanUb = kRedOutUb + kRowBytes;        // 64 B
    static constexpr uint32_t kRedMarkerUb = kRedPlanUb + 64U;           // 32 B
    static constexpr uint32_t kRedScanOutUb = 45056U;                    // 16 * 32 * 4 = 2048 B
    static constexpr uint32_t kRedScanCntUb = kRedScanOutUb + kRanks * kScanCompactStride * 4U; // 64 B
    static_assert(kRedScanCntUb + 64U <= kUbBytes);


public:
    __aicore__ inline void Run(GM_ADDR comm, GM_ADDR expert, GM_ADDR destinations, GM_ADDR counts,
                               GM_ADDR plan, GM_ADDR output, uint32_t experts, uint32_t bs, uint32_t rowLimit,
                               uint32_t planPitch)
    {
        args_ = reinterpret_cast<const __gm__ UbxDispatch::CommArgs*>(comm);
        rank_ = args_->rank;
        util_set_ffts_config(args_->fftsVal);
        core_ = GetBlockIdx();
        if (core_ >= kCores) {
            PipeBarrier<PIPE_ALL>();
            return;
        }
        // Undo peer_buffer_base()'s per-rank 1024B bias to recover the exact symmetric SHMEM heap base.
        base_ = PeerUrmaBase(rank_);
        bs_ = bs;
        planPitch_ = planPitch;
        waves_ = (bs + kWaveTokens - 1U) / kWaveTokens;
        ub_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, kUbBytes);

        for (uint32_t tile = 0; tile < Pair8Layout::Tiles(kRowHidden); ++tile) {
            column_ = tile * kHidden;
            RunTile(expert, destinations, counts, plan, output, experts, rowLimit);
        }
    }

private:
    __aicore__ inline uint32_t ValidWidth() const
    {
        if constexpr (kRowHidden % kHidden == 0U) return kHidden;
        return kRowHidden - column_ < kHidden ? kRowHidden - column_ : kHidden;
    }

    __aicore__ inline void ReadExpert(LocalTensor<uint16_t> dst, GlobalTensor<uint16_t>& src, uint32_t row)
    {
        DataCopy(dst, src[uint64_t(row) * kRowHidden + column_], ValidWidth());
        if constexpr (kRowHidden % kHidden != 0) {
            if (ValidWidth() < kHidden) {
                Fence<HardEvent::MTE2_V>(EVENT_ID6);
                Duplicate(dst[ValidWidth()].ReinterpretCast<float>(), 0.0f, (kHidden - ValidWidth()) / 2U);
                Fence<HardEvent::V_MTE3>(EVENT_ID6);
            }
        }
    }

    __aicore__ inline void RunTile(GM_ADDR expert, GM_ADDR destinations, GM_ADDR counts, GM_ADDR plan,
                                   GM_ADDR output, uint32_t experts, uint32_t rowLimit)
    {
        const bool isReducer = (core_ >= 10U && core_ < 42U);
        auto m = ub_[isReducer ? kRedMarkerUb : kMarkerUb].ReinterpretCast<uint64_t>();
        ReadGm(m, base_ + EpochOff(core_), kLine, true);
        epoch_ = m.GetValue(0U) + 1ULL;
        if (!epoch_) { Trap(); return; }
        bank_ = uint32_t(epoch_ & 1ULL);
        WriteMarker(m, base_ + EpochOff(core_), epoch_);
        WriteMarker(m, base_ + EpochSrcOff(core_), epoch_);

        if (core_ >= 42U) {
            RunStage0Stager(expert);
        } else if (core_ < 7U || core_ == 9U) {
            RunStage0Sender(expert);
        } else if (core_ == 7U) {
            RunStage1Sender(plan);
        } else if (core_ == 8U) {
            RunCoordinator();
        } else {
            RunReducer(destinations, counts, experts, rowLimit, plan, output);
        }

        if (core_ == 0U) {
            WaitAllConsumerDone();
            auto cm = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
            for (uint32_t i = 0; i < 4U; ++i) cm.SetValue(i, epoch_);
            Fence<HardEvent::S_MTE3>(EVENT_ID6);
            for (uint32_t p = 0; p < kRanks; ++p) {
                if (p != rank_) {
                    const uint64_t dst = PeerUrmaBase(p) + CreditOff(rank_, bank_);
                    DataCopy(Gm<uint64_t>(dst, true), cm, 4U);
                }
            }
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ static constexpr uint64_t DirectOff(uint32_t bank, uint32_t t, uint32_t k)
    {
        return kDirectOffset + uint64_t(bank) * kDirectBankBytes + (uint64_t(t) * kSlots + k) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t RelayOff(uint32_t bank, uint32_t t, uint32_t k)
    {
        return kRelayOffset + uint64_t(bank) * kRelayBankBytes + (uint64_t(t) * kSlots + k) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t StageOff(uint32_t bank, uint32_t t)
    {
        return kStageOffset + uint64_t(bank) * kStageBankBytes + uint64_t(t) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t RetOff(uint32_t bank, uint32_t t)
    {
        return kRetOffset + uint64_t(bank) * kRetBankBytes + uint64_t(t) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t ExpertStageOff(uint32_t bank, uint32_t senderCore, uint32_t slot)
    {
        return kExpertStageOffset + uint64_t(bank) * kExpertStageBankBytes +
               (uint64_t(senderCore) * kStageRingRows + slot) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t EpochOff(uint32_t c) { return kControlOffset + kEpochCtrl + uint64_t(c) * kLine; }
    __aicore__ static constexpr uint64_t EpochSrcOff(uint32_t c) { return kControlOffset + kEpochSrcCtrl + uint64_t(c) * kLine; }
    __aicore__ static constexpr uint64_t CreditOff(uint32_t p, uint32_t b)
    {
        return kControlOffset + kCreditCtrl + (uint64_t(p) * 2U + b) * kLine;
    }
    __aicore__ static constexpr uint64_t ConsumerDoneOff(uint32_t b, uint32_t c)
    {
        return kControlOffset + kConsumerDoneCtrl + (uint64_t(b) * kCores + c) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveRelayOff(uint32_t b, uint32_t sender, uint32_t w)
    {
        return kControlOffset + kWaveRelayCtrl + ((uint64_t(b) * kMaxWaves + w) * kRanks + sender) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveDirectOff(uint32_t b, uint32_t sender, uint32_t w)
    {
        return kControlOffset + kWaveDirectCtrl + ((uint64_t(b) * kMaxWaves + w) * kRanks + sender) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveStage1Off(uint32_t b, uint32_t w)
    {
        return kControlOffset + kWaveStage1Ctrl + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t PartialDoneOff(uint32_t b, uint32_t r, uint32_t w)
    {
        return kControlOffset + kPartialDoneCtrl + ((uint64_t(b) * kMaxWaves + w) * kReducers + r) * kLine;
    }
    __aicore__ static constexpr uint64_t PartialWaveReadyOff(uint32_t b, uint32_t w)
    {
        return kControlOffset + kPartialWaveReadyCtrl + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveRelayReadyOff(uint32_t b, uint32_t w, uint32_t rep)
    {
        return kControlOffset + kWaveRelayReadyCtrl + ((uint64_t(b) * kMaxWaves + w) * kReadyReplicas + rep) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveDirectReadyOff(uint32_t b, uint32_t w, uint32_t rep)
    {
        return kControlOffset + kWaveDirectReadyCtrl + ((uint64_t(b) * kMaxWaves + w) * kReadyReplicas + rep) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveStage1ReadyOff(uint32_t b, uint32_t w, uint32_t rep)
    {
        return kControlOffset + kWaveStage1ReadyCtrl + ((uint64_t(b) * kMaxWaves + w) * kReadyReplicas + rep) * kLine;
    }
    __aicore__ static constexpr uint64_t StageReadyOff(uint32_t b, uint32_t senderCore, uint32_t bucket)
    {
        return kControlOffset + kStageReadyCtrl + ((uint64_t(b) * 7U + senderCore) * (2U * kMaxWaves) + bucket) * kLine;
    }
    __aicore__ static constexpr uint64_t StageW0ProgOff(uint32_t b, uint32_t senderCore)
    {
        return kControlOffset + kStageW0ProgCtrl + (uint64_t(b) * 7U + senderCore) * kLine;
    }
    __aicore__ static constexpr uint64_t ScanMetaOff(uint32_t b, uint32_t r)
    {
        return kControlOffset + kScanMetaCtrl + (uint64_t(b) * kReducers + r) * 64ULL;
    }
    __aicore__ static constexpr uint64_t ScanDataOff(uint32_t b, uint32_t owner, uint32_t r)
    {
        return kScanDataOffset + uint64_t(b) * kScanDataBankBytes +
               (uint64_t(owner) * kReducers + r) * kScanMaxPerReducer * sizeof(uint32_t);
    }
    __aicore__ static constexpr uint64_t ScanCompactOff(uint32_t b, uint32_t owner, uint32_t r)
    {
        return kScanCompactOffset + uint64_t(b) * kScanCompactBankBytes +
               (uint64_t(owner) * kReducers + r) * kScanCompactStride * sizeof(uint32_t);
    }

    __aicore__ inline void WaitCredit(uint32_t peer)
    {
        if (epoch_ <= 2ULL) return;
        const uint64_t need = epoch_ - 2ULL;
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        const uint64_t addr = base_ + CreditOff(peer, bank_);
        do {
            ReadGm(m, addr, kLine, true);
        } while (m.GetValue(0U) < need);
    }

    __aicore__ inline void WaitAllConsumerDone()
    {
        auto st = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        const uint64_t addr = base_ + ConsumerDoneOff(bank_, 0U);
        while (true) {
            ReadGm(st, addr, kCores * kLine, true);
            bool ok = true;
            for (uint32_t c = 1U; c < kCores; ++c) {
                if (st.GetValue(c * (kLine / sizeof(uint64_t))) < epoch_) {
                    ok = false;
                    break;
                }
            }
            if (ok) return;
        }
    }

    __aicore__ inline uint64_t PeerUrmaBase(uint32_t peer) const
    {
        return reinterpret_cast<uint64_t>(args_->peerMems[peer]) - uint64_t(peer) * 1024ULL + kUrmaBase;
    }

    // Sender IDs 0..2 address the three other ranks in the local four-card group.
    __aicore__ static constexpr bool FmDirectOnly(uint32_t senderCore) { return senderCore < 3U; }

    __aicore__ inline uint32_t PeerForSender(uint32_t senderCore) const
    {
        const uint32_t quadBase = rank_ & ~3U;
        const uint32_t quadPos = rank_ & 3U;
        const uint32_t otherQuadBase = quadBase ^ 4U;
        if (senderCore < 3U) return quadBase + ((quadPos + senderCore + 1U) & 3U);
        if (senderCore < 7U) return otherQuadBase + (senderCore - 3U);
        return rank_;
    }

    __aicore__ inline void WaitScanDoneAndReadCounts()
    {
        // Fused 64B ScanMeta per reducer: u16[0..15] counts, u64[4] epoch, u64[5] overflowMask.
        auto meta = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        const uint64_t metaAddr = base_ + ScanMetaOff(bank_, 0U);
        while (true) {
            ReadGm(meta, metaAddr, kReducers * 64U, true);
            bool ok = true;
            for (uint32_t r = 0; r < kReducers; ++r) {
                if (meta.GetValue(r * 8U + 4U) < epoch_) {
                    ok = false;
                    break;
                }
            }
            if (ok) return;
        }
    }

    __aicore__ inline uint32_t SumOwnerCount(uint32_t owner) const
    {
        auto* meta16 = reinterpret_cast<__ubuf__ const uint16_t*>(ub_[kStatusUb].GetPhyAddr());
        uint32_t sum = 0U;
        for (uint32_t r = 0; r < kReducers; ++r) {
            sum += uint32_t(meta16[r * 32U + owner]);
        }
        return sum;
    }

    __aicore__ inline uint32_t CollectOwnerBuckets(
        uint32_t owner, uint32_t phase, uint16_t* head, uint16_t* count, uint32_t totalIn)
    {
        uint16_t tail[kMaxWaves];
        for (uint32_t w = 0; w < waves_; ++w) {
            head[2U * w + phase] = 0xFFFFU;
            tail[w] = 0xFFFFU;
            count[2U * w + phase] = 0U;
        }
        auto* meta16 = reinterpret_cast<__ubuf__ const uint16_t*>(ub_[kStatusUb].GetPhyAddr());
        auto ownerBuf = ub_[kPayloadUb].ReinterpretCast<uint32_t>();
        // Fast path: single 4 KiB ReadGm for all 32 reducers' compact slices (8x smaller than 32 KiB).
        ReadGm(ownerBuf, base_ + ScanCompactOff(bank_, owner, 0U),
               kReducers * kScanCompactStride * sizeof(uint32_t), true);
        auto* op = reinterpret_cast<__ubuf__ const uint32_t*>(ownerBuf.GetPhyAddr());
        auto tile = ub_[kRouteTileUb].ReinterpretCast<uint32_t>();
        auto* tp = reinterpret_cast<__ubuf__ const uint32_t*>(tile.GetPhyAddr());
        auto* mp = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto* np = reinterpret_cast<__ubuf__ uint16_t*>(ub_[kNextUb].GetPhyAddr());
        uint32_t total = totalIn;
        for (uint32_t r = 0; r < kReducers; ++r) {
            const uint32_t c = uint32_t(meta16[r * 32U + owner]);
            if (c == 0U) continue;
            if (c <= kScanCompactStride) {
                const __ubuf__ uint32_t* rp = op + r * kScanCompactStride;
                for (uint32_t i = 0; i < c; ++i) {
                    if (total >= kMaxMatched) { Trap(); return 0U; }
                    const uint32_t packed = rp[i];
                    const uint32_t tok = (packed >> 3U) & 511U;
                    const uint32_t w = tok >> 6U;
                    const uint32_t b = 2U * w + phase;
                    const uint16_t idx = uint16_t(total++);
                    mp[idx] = packed;
                    np[idx] = 0xFFFFU;
                    if (head[b] == 0xFFFFU) {
                        head[b] = idx;
                    } else {
                        np[tail[w]] = idx;
                    }
                    tail[w] = idx;
                    ++count[b];
                }
            } else {
                // Skewed owner (>32 rows from one reducer): stream from ScanDataOff in 256-entry chunks.
                for (uint32_t off = 0U; off < c; off += kScanChunkRows) {
                    const uint32_t chunk = (c - off < kScanChunkRows) ? (c - off) : kScanChunkRows;
                    const uint32_t aligned = (chunk + 7U) & ~7U;
                    ReadGm(tile, base_ + ScanDataOff(bank_, owner, r) + uint64_t(off) * sizeof(uint32_t),
                           aligned * sizeof(uint32_t), true);
                    for (uint32_t i = 0; i < chunk; ++i) {
                        if (total >= kMaxMatched) { Trap(); return 0U; }
                        const uint32_t packed = tp[i];
                        const uint32_t tok = (packed >> 3U) & 511U;
                        const uint32_t w = tok >> 6U;
                        const uint32_t b = 2U * w + phase;
                        const uint16_t idx = uint16_t(total++);
                        mp[idx] = packed;
                        np[idx] = 0xFFFFU;
                        if (head[b] == 0xFFFFU) {
                            head[b] = idx;
                        } else {
                            np[tail[w]] = idx;
                        }
                        tail[w] = idx;
                        ++count[b];
                    }
                }
            }
        }
        return total;
    }

    __aicore__ inline void StageBucketPipelined(
        GlobalTensor<uint16_t>& expertGm, uint16_t cur, uint32_t senderCore, uint32_t baseSlot)
    {
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto* np = reinterpret_cast<__ubuf__ const uint16_t*>(ub_[kNextUb].GetPhyAddr());
        uint32_t slot = baseSlot;
        uint32_t ping = 0U;
        bool inFlight[2]{false, false};
        while (cur != 0xFFFFU) {
            if (inFlight[ping]) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
                inFlight[ping] = false;
            }
            uint32_t expRows[4];
            uint32_t chunk = 0U;
            while (cur != 0xFFFFU && chunk < 4U) {
                expRows[chunk++] = mp[cur] >> 12U;
                cur = np[cur];
            }
            const uint32_t ubBase = kPayloadUb + ping * 4U * kRowBytes;
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                ReadExpert(buf, expertGm, expRows[c]);
            }
            SetFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
            WaitFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                const uint64_t dst = base_ + ExpertStageOff(bank_, senderCore, slot + c);
                DataCopy(Gm<uint16_t>(dst, true), buf, kHidden);
            }
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
            inFlight[ping] = true;
            slot += chunk;
            ping ^= 1U;
        }
        for (uint32_t p = 0; p < 2U; ++p) {
            if (inFlight[p]) WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(p));
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
    }

    __aicore__ inline void StageWave0Streaming(
        GlobalTensor<uint16_t>& expertGm, uint16_t cur, uint32_t senderCore, LocalTensor<uint64_t>& m)
    {
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto* np = reinterpret_cast<__ubuf__ const uint16_t*>(ub_[kNextUb].GetPhyAddr());
        const uint64_t progAddr = base_ + StageW0ProgOff(bank_, senderCore);
        const uint64_t epTag = epoch_ << 16U;
        // Chunk 0 (first 4 rows): publish immediately to ignite Clos NIC early.
        uint32_t expRows[4];
        uint32_t chunk = 0U;
        while (cur != 0xFFFFU && chunk < 4U) {
            expRows[chunk++] = mp[cur] >> 12U;
            cur = np[cur];
        }
        for (uint32_t c = 0; c < chunk; ++c) {
            auto buf = ub_[kPayloadUb + c * kRowBytes].ReinterpretCast<uint16_t>();
            ReadExpert(buf, expertGm, expRows[c]);
        }
        Fence<HardEvent::MTE2_MTE3>(EVENT_ID0);
        for (uint32_t c = 0; c < chunk; ++c) {
            auto buf = ub_[kPayloadUb + c * kRowBytes].ReinterpretCast<uint16_t>();
            DataCopy(Gm<uint16_t>(base_ + ExpertStageOff(bank_, senderCore, c), true), buf, kHidden);
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        WriteMarker(m, progAddr, epTag | uint64_t(chunk));
        // Remaining rows of Wave 0: full ping-pong pipelined staging.
        if (cur != 0xFFFFU) {
            StageBucketPipelined(expertGm, cur, senderCore, chunk);
        }
    }

    __aicore__ inline void CopyDirectWaves(GM_ADDR expertAddr, uint32_t peer, uint64_t inbox, uint32_t first, uint32_t step)
    {
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        uint16_t lhead[2U * kMaxWaves];
        uint16_t lcount[2U * kMaxWaves];
        CollectOwnerBuckets(peer, 1U, lhead, lcount, 0U);
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto* np = reinterpret_cast<__ubuf__ const uint16_t*>(ub_[kNextUb].GetPhyAddr());
        GlobalTensor<uint16_t> expertGm;
        expertGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));
        for (uint32_t w = first; w < waves_; w += step) {
            uint16_t cur = lhead[2U * w + 1U];
            uint32_t ping = 0U;
            bool inFlight[2]{false, false};
            while (cur != 0xFFFFU) {
                if (inFlight[ping]) {
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
                    inFlight[ping] = false;
                }
                uint32_t expRows[4];
                uint64_t dsts[4];
                uint32_t chunk = 0U;
                while (cur != 0xFFFFU && chunk < 4U) {
                    const uint32_t packed = mp[cur];
                    expRows[chunk] = packed >> 12U;
                    const uint32_t tok = (packed >> 3U) & 511U;
                    const uint32_t k = packed & 7U;
                    dsts[chunk] = inbox + DirectOff(bank_, tok, k);
                    ++chunk;
                    cur = np[cur];
                }
                const uint32_t ubBase = kPayloadUb + ping * 4U * kRowBytes;
                for (uint32_t c = 0; c < chunk; ++c) {
                    auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                    ReadExpert(buf, expertGm, expRows[c]);
                }
                SetFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
                WaitFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
                for (uint32_t c = 0; c < chunk; ++c) {
                    auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                    DataCopy(Gm<uint16_t>(dsts[c], true), buf, kHidden);
                }
                SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
                inFlight[ping] = true;
                ping ^= 1U;
            }
            for (uint32_t p = 0; p < 2U; ++p) {
                if (inFlight[p]) WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(p));
            }
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
            WriteMarker(m, inbox + WaveDirectOff(bank_, rank_, w), epoch_);
        }
    }

    __aicore__ inline void RunStage0Stager(GM_ADDR expertAddr)
    {
        const uint32_t idx = core_ - 42U;
        const uint32_t senderCore = idx >> 1U;
        const uint32_t myPhase = idx & 1U;  // 0 = Relay buckets, 1 = Direct buckets
        const bool directOnly = FmDirectOnly(senderCore);
        if (directOnly && myPhase == 1U) {
            WaitScanDoneAndReadCounts();
            const uint32_t peer = PeerForSender(senderCore);
            WaitCredit(peer);
            CopyDirectWaves(expertAddr, peer, PeerUrmaBase(peer), 0U, 1U);
            auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
            WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
            return;
        }
        const uint32_t myPeer = PeerForSender(senderCore);
        const uint32_t relayOwner = myPeer ^ 8U;
        const uint32_t directOwner = myPeer;
        const uint32_t myOwner = myPhase ? directOwner : relayOwner;

        WaitScanDoneAndReadCounts();
        const uint32_t relayTotal = SumOwnerCount(relayOwner);
        const uint32_t directTotal = directOnly ? 0U : SumOwnerCount(directOwner);
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        if (relayTotal + directTotal <= kStageRingRows) {
            uint16_t head[2U * kMaxWaves];
            uint16_t count[2U * kMaxWaves];
            CollectOwnerBuckets(myOwner, myPhase, head, count, 0U);
            uint32_t slot = myPhase ? relayTotal : 0U;
            GlobalTensor<uint16_t> expertGm;
            expertGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));
            for (uint32_t w = 0; w < waves_; ++w) {
                const uint32_t b = 2U * w + myPhase;
                if (myPhase == 0U && w == 0U) {
                    if (head[b] != 0xFFFFU) {
                        StageWave0Streaming(expertGm, head[b], senderCore, m);
                        slot += count[b];
                    }
                    WriteMarker(m, base_ + StageW0ProgOff(bank_, senderCore), (epoch_ << 16U) | uint64_t(count[b]));
                } else {
                    if (head[b] != 0xFFFFU) {
                        StageBucketPipelined(expertGm, head[b], senderCore, slot);
                        slot += count[b];
                    }
                    WriteMarker(m, base_ + StageReadyOff(bank_, senderCore, b), epoch_);
                }
            }
        }
        // Core 42 (FM peer 0 Relay stager) finishes early and helps core 9 copy odd Local Direct waves.
        if (core_ == 42U) {
            CopyDirectWaves(expertAddr, rank_, base_, 1U, 2U);
        }
        WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
    }

    __aicore__ inline void RunStage0Sender(GM_ADDR expertAddr)
    {
        const bool isLocal = (core_ == 9U);
        const uint32_t myPeer = PeerForSender(core_);
        const uint32_t qp = (core_ < 3U) ? 0U : (core_ - 3U);
        const uint32_t relayOwner = myPeer ^ 8U;
        const uint32_t directOwner = myPeer;

        WaitScanDoneAndReadCounts();
        const bool directOnly = FmDirectOnly(core_);
        const uint32_t directTotal = directOnly ? 0U : SumOwnerCount(directOwner);
        uint16_t head[2U * kMaxWaves];
        uint16_t count[2U * kMaxWaves];
        // Collect Relay routes immediately; defer Direct route read until after Relay phase.
        const uint32_t relayTotal = CollectOwnerBuckets(relayOwner, 0U, head, count, 0U);
        const uint32_t total = relayTotal + directTotal;
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto* np = reinterpret_cast<__ubuf__ const uint16_t*>(ub_[kNextUb].GetPhyAddr());

        GlobalTensor<uint16_t> expertGm;
        expertGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));

        if (isLocal) {
            auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
            // Core 42 handles odd self DIRECT waves. Each remote peer has exactly one payload/marker writer.
            constexpr uint32_t phases = 2U;
            for (uint32_t phase = 0; phase < phases; ++phase) {
                if (phase == 1U) {
                    CollectOwnerBuckets(directOwner, 1U, head, count, relayTotal);
                }
                const uint32_t wStep = (phase == 1U) ? 2U : 1U;
                for (uint32_t w = 0; w < waves_; w += wStep) {
                    uint16_t cur = head[2U * w + phase];
                    uint32_t ping = 0U;
                    bool inFlight[2]{false, false};
                    while (cur != 0xFFFFU) {
                        if (inFlight[ping]) {
                            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
                            inFlight[ping] = false;
                        }
                        uint32_t expRows[4];
                        uint64_t dsts[4];
                        uint32_t chunk = 0U;
                        while (cur != 0xFFFFU && chunk < 4U) {
                            const uint32_t packed = mp[cur];
                            expRows[chunk] = packed >> 12U;
                            const uint32_t tok = (packed >> 3U) & 511U;
                            const uint32_t k = packed & 7U;
                            dsts[chunk] = base_ + (phase == 0U ? RelayOff(bank_, tok, k) : DirectOff(bank_, tok, k));
                            ++chunk;
                            cur = np[cur];
                        }
                        const uint32_t ubBase = kPayloadUb + ping * 4U * kRowBytes;
                        for (uint32_t c = 0; c < chunk; ++c) {
                            auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                            ReadExpert(buf, expertGm, expRows[c]);
                        }
                        SetFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
                        WaitFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
                        for (uint32_t c = 0; c < chunk; ++c) {
                            auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                            DataCopy(Gm<uint16_t>(dsts[c], true), buf, kHidden);
                        }
                        SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
                        inFlight[ping] = true;
                        ping ^= 1U;
                    }
                    for (uint32_t p = 0; p < 2U; ++p) {
                        if (inFlight[p]) WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(p));
                    }
                    Fence<HardEvent::MTE3_S>(EVENT_ID6);
                    const uint64_t wOff = (phase == 0U) ? WaveRelayOff(bank_, rank_, w) : WaveDirectOff(bank_, rank_, w);
                    WriteMarker(m, base_ + wOff, epoch_);
                }
            }
            WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
            return;
        }

        // URMA Stage-0 sender (core 0..6)
        WaitCredit(myPeer);
        UrmaBatch batch;
        batch.Init(base_, rank_, core_, qp, ub_[kWqeScratchUb]);
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();

        if (total <= kStageRingRows) {
            // Fast path: True Relay-First with Wave 0 streaming handoff (4-row chunks).
            uint32_t slot = 0U;
            {
                // Wave 0 Relay: stream chunks as soon as stager finishes each 4-row chunk.
                uint32_t sent = 0U;
                uint16_t cur = head[0U];
                const uint32_t w0Count = count[0U];
                const uint64_t progAddr = base_ + StageW0ProgOff(bank_, core_);
                const uint64_t epTag = epoch_ << 16U;
                while (sent < w0Count) {
                    uint64_t v = 0ULL;
                    do {
                        ReadGm(m, progAddr, kLine, true);
                        v = m.GetValue(0U);
                    } while (v < epTag || uint32_t(v & 0xFFFFU) <= sent);
                    const uint32_t avail = uint32_t(v & 0xFFFFU);
                    while (sent < avail && cur != 0xFFFFU) {
                        const uint32_t packed = mp[cur];
                        const uint32_t tok = (packed >> 3U) & 511U;
                        const uint32_t k = packed & 7U;
                        batch.EnqueuePut(myPeer, RelayOff(bank_, tok, k), base_ + ExpertStageOff(bank_, core_, slot), kRowBytes);
                        cur = np[cur];
                        ++slot;
                        ++sent;
                    }
                    if (sent <= 4U) batch.FlushBatch();
                }
                batch.PublishWave(myPeer, WaveRelayOff(bank_, rank_, 0U));
            }
            for (uint32_t w = 1U; w < waves_; ++w) {
                const uint32_t b = 2U * w;
                const uint64_t rAddr = base_ + StageReadyOff(bank_, core_, b);
                do {
                    ReadGm(m, rAddr, kLine, true);
                } while (m.GetValue(0U) < epoch_);
                for (uint16_t cur = head[b]; cur != 0xFFFFU; cur = np[cur], ++slot) {
                    const uint32_t packed = mp[cur];
                    const uint32_t tok = (packed >> 3U) & 511U;
                    const uint32_t k = packed & 7U;
                    batch.EnqueuePut(myPeer, RelayOff(bank_, tok, k), base_ + ExpertStageOff(bank_, core_, slot), kRowBytes);
                }
                batch.PublishWave(myPeer, WaveRelayOff(bank_, rank_, w));
            }
            if (!directOnly) {
                // Now collect Direct routes (overlaps with Relay waves in flight on the wire).
                CollectOwnerBuckets(directOwner, 1U, head, count, relayTotal);
                slot = relayTotal;
                for (uint32_t w = 0; w < waves_; ++w) {
                    const uint32_t b = 2U * w + 1U;
                    const uint64_t rAddr = base_ + StageReadyOff(bank_, core_, b);
                    do {
                        ReadGm(m, rAddr, kLine, true);
                    } while (m.GetValue(0U) < epoch_);
                    for (uint16_t cur = head[b]; cur != 0xFFFFU; cur = np[cur], ++slot) {
                        const uint32_t packed = mp[cur];
                        const uint32_t tok = (packed >> 3U) & 511U;
                        const uint32_t k = packed & 7U;
                        batch.EnqueuePut(myPeer, DirectOff(bank_, tok, k), base_ + ExpertStageOff(bank_, core_, slot), kRowBytes);
                    }
                    batch.PublishWave(myPeer, WaveDirectOff(bank_, rank_, w));
                }
            }
        } else {
            // Skew fallback (>2048 rows to one peer): inline pipelined staging with ring wrap.
            if (!directOnly) CollectOwnerBuckets(directOwner, 1U, head, count, relayTotal);
            uint32_t ringSlot = 0U;
            const uint32_t phases = directOnly ? 1U : 2U;
            for (uint32_t phase = 0; phase < phases; ++phase) {
                for (uint32_t w = 0; w < waves_; ++w) {
                    uint16_t cur = head[2U * w + phase];
                    while (cur != 0xFFFFU) {
                        if (ringSlot + 4U > kStageRingRows) {
                            batch.QuietAll();
                            ringSlot = 0U;
                        }
                        uint32_t expRows[4];
                        uint64_t dstOffs[4];
                        uint64_t srcAddrs[4];
                        uint32_t chunk = 0U;
                        while (cur != 0xFFFFU && chunk < 4U) {
                            const uint32_t packed = mp[cur];
                            expRows[chunk] = packed >> 12U;
                            const uint32_t tok = (packed >> 3U) & 511U;
                            const uint32_t k = packed & 7U;
                            dstOffs[chunk] = (phase == 0U) ? RelayOff(bank_, tok, k) : DirectOff(bank_, tok, k);
                            srcAddrs[chunk] = base_ + ExpertStageOff(bank_, core_, ringSlot + chunk);
                            ++chunk;
                            cur = np[cur];
                        }
                        for (uint32_t c = 0; c < chunk; ++c) {
                            auto buf = ub_[kPayloadUb + c * kRowBytes].ReinterpretCast<uint16_t>();
                            ReadExpert(buf, expertGm, expRows[c]);
                        }
                        Fence<HardEvent::MTE2_MTE3>(EVENT_ID0);
                        for (uint32_t c = 0; c < chunk; ++c) {
                            auto buf = ub_[kPayloadUb + c * kRowBytes].ReinterpretCast<uint16_t>();
                            DataCopy(Gm<uint16_t>(srcAddrs[c], true), buf, kHidden);
                        }
                        Fence<HardEvent::MTE3_S>(EVENT_ID6);
                        for (uint32_t c = 0; c < chunk; ++c) {
                            batch.EnqueuePut(myPeer, dstOffs[c], srcAddrs[c], kRowBytes);
                        }
                        ringSlot += chunk;
                        Fence<HardEvent::S_MTE2>(EVENT_ID6);
                    }
                    const uint64_t wOff = (phase == 0U) ? WaveRelayOff(bank_, rank_, w) : WaveDirectOff(bank_, rank_, w);
                    batch.PublishWave(myPeer, wOff);
                }
            }
        }
        batch.QuietAll();
        if (core_ != 0U) {
            WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
        }
    }

    __aicore__ inline void RunStage1Sender(GM_ADDR planAddr)
    {
        const uint32_t partner = rank_ ^ 8U;
        WaitCredit(partner);
        UrmaBatch batch;
        batch.Init(base_, rank_, core_, 4U, ub_[kWqeScratchUb]);
        GlobalTensor<int32_t> plansGm;
        plansGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(planAddr));
        auto planBuf = ub_[kStage1PlanUb].ReinterpretCast<uint32_t>();
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();

        for (uint32_t w = 0; w < waves_; ++w) {
            const uint32_t t0 = w * kWaveTokens;
            const uint32_t left = bs_ - t0;
            const uint32_t n = left < kWaveTokens ? left : kWaveTokens;
            Fence<HardEvent::S_MTE2>(EVENT_ID6);
            DataCopy(planBuf.ReinterpretCast<int32_t>(), plansGm[(planPitch_ + t0) * 16U], n * 16U);
            Fence<HardEvent::MTE2_S>(EVENT_ID6);

            const uint64_t readyAddr = base_ + PartialWaveReadyOff(bank_, w);
            do {
                ReadGm(m, readyAddr, kLine, true);
            } while (m.GetValue(0U) < epoch_);

            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t masks = planBuf.GetValue(i * 16U);
                if ((masks >> 8U) != 0U) {
                    const uint32_t tok = t0 + i;
                    batch.EnqueuePut(partner, RetOff(bank_, tok), base_ + StageOff(bank_, tok), kRowBytes);
                }
            }
            batch.PublishWave(partner, WaveStage1Off(bank_, w));
        }
        batch.QuietAll();
        WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
    }

    __aicore__ inline void PublishReplicas(uint64_t baseOff, LocalTensor<uint64_t>& epMark)
    {
        for (uint32_t rep = 0; rep < kReadyReplicas; ++rep) {
            DataCopy(Gm<uint64_t>(base_ + baseOff + uint64_t(rep) * kLine, true), epMark, 4U);
        }
    }

    __aicore__ inline void RunCoordinator()
    {
        auto epMark = ub_[kEpochMarkerUb].ReinterpretCast<uint64_t>();
        for (uint32_t i = 0; i < 4U; ++i) epMark.SetValue(i, epoch_);
        Fence<HardEvent::S_MTE3>(EVENT_ID6);

        auto st = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        const uint32_t halfBase = rank_ & ~7U;
        uint32_t relayW = 0U, directW = 0U, stage1W = 0U, partialW = 0U;

        while (relayW < waves_ || directW < waves_ || stage1W < waves_ || partialW < waves_) {
            if (relayW < waves_) {
                ReadGm(st, base_ + WaveRelayOff(bank_, halfBase, relayW), 8U * kLine, true);
                bool ok = true;
                for (uint32_t i = 0; i < 8U; ++i) {
                    if (st.GetValue(i * (kLine / sizeof(uint64_t))) < epoch_) { ok = false; break; }
                }
                if (ok) {
                    PublishReplicas(WaveRelayReadyOff(bank_, relayW, 0U), epMark);
                    ++relayW;
                }
            }
            if (directW < waves_) {
                ReadGm(st, base_ + WaveDirectOff(bank_, halfBase, directW), 8U * kLine, true);
                bool ok = true;
                for (uint32_t i = 0; i < 8U; ++i) {
                    if (st.GetValue(i * (kLine / sizeof(uint64_t))) < epoch_) { ok = false; break; }
                }
                if (ok) {
                    PublishReplicas(WaveDirectReadyOff(bank_, directW, 0U), epMark);
                    ++directW;
                }
            }
            if (stage1W < waves_) {
                ReadGm(st, base_ + WaveStage1Off(bank_, stage1W), kLine, true);
                if (st.GetValue(0U) >= epoch_) {
                    PublishReplicas(WaveStage1ReadyOff(bank_, stage1W, 0U), epMark);
                    ++stage1W;
                }
            }
            if (partialW < waves_) {
                ReadGm(st, base_ + PartialDoneOff(bank_, 0U, partialW), kReducers * kLine, true);
                bool ok = true;
                for (uint32_t r = 0; r < kReducers; ++r) {
                    if (st.GetValue(r * (kLine / sizeof(uint64_t))) < epoch_) { ok = false; break; }
                }
                if (ok) {
                    DataCopy(Gm<uint64_t>(base_ + PartialWaveReadyOff(bank_, partialW), true), epMark, 4U);
                    ++partialW;
                }
            }
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
    }

    __aicore__ inline void ReduceMask(uint32_t mask, uint64_t rowBase, LocalTensor<float>& weights)
    {
        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        while (mask) {
            const uint32_t a = __builtin_ctz(mask);
            mask &= mask - 1U;
            const uint32_t al = queue_.Acquire();
            auto inA = ub_[kRedInputsUb + al * kRowBytes].ReinterpretCast<uint16_t>();
            DataCopy(inA, Gm<uint16_t>(rowBase + uint64_t(a) * kRowBytes, true), kHidden);
            queue_.Loaded(al);
            if (!mask) {
                queue_.WaitLoaded(al);
                WeightedAdd(reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inA.GetPhyAddr()),
                            weights.GetValue(a));
                PipeBarrier<PIPE_V>();
                queue_.Release(al);
                break;
            }
            const uint32_t b = __builtin_ctz(mask);
            mask &= mask - 1U;
            const uint32_t bl = queue_.Acquire();
            auto inB = ub_[kRedInputsUb + bl * kRowBytes].ReinterpretCast<uint16_t>();
            DataCopy(inB, Gm<uint16_t>(rowBase + uint64_t(b) * kRowBytes, true), kHidden);
            queue_.Loaded(bl);
            queue_.WaitLoaded(al);
            queue_.WaitLoaded(bl);
            Pair8Reduce::AddTwo(reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inA.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inB.GetPhyAddr()),
                                weights.GetValue(a), weights.GetValue(b));
            PipeBarrier<PIPE_V>();
            queue_.Release(al);
            queue_.Release(bl);
        }
    }

    __aicore__ inline void RunReducer(
        GM_ADDR destAddr, GM_ADDR countsAddr, uint32_t experts, uint32_t rowLimit,
        GM_ADDR planAddr, GM_ADDR outputAddr)
    {
        const uint32_t r = core_ - 10U;
        const uint32_t rep = core_ & (kReadyReplicas - 1U);
        auto m = ub_[kRedMarkerUb].ReinterpretCast<uint64_t>();

        // Phase 0 (t=0): all 32 reducers partition destinations[0..rows) into 16 owner buckets in parallel.
        {
            auto cntGmBuf = ub_[kRedScanCntUb].ReinterpretCast<int32_t>();
            GlobalTensor<int32_t> countGm;
            countGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(countsAddr));
            Fence<HardEvent::S_MTE2>(EVENT_ID6);
            DataCopyPad(cntGmBuf, countGm[experts - 1U], {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
            Fence<HardEvent::MTE2_S>(EVENT_ID6);
            const uint32_t rows = uint32_t(cntGmBuf.GetValue(0U));
            if (rows > rowLimit) { Trap(); return; }

            const uint32_t beg = (r * rows) / kReducers;
            const uint32_t end = ((r + 1U) * rows) / kReducers;
            if (end - beg > kScanMaxPerReducer) { Trap(); return; }

            auto metaBuf = ub_[kRedScanCntUb].ReinterpretCast<uint64_t>();
            auto* cntPtr = reinterpret_cast<__ubuf__ uint16_t*>(metaBuf.GetPhyAddr());
            auto* meta64 = reinterpret_cast<__ubuf__ uint64_t*>(metaBuf.GetPhyAddr());
            for (uint32_t i = 0; i < 8U; ++i) meta64[i] = 0ULL;

            uint32_t flushed[kRanks]{};
            uint32_t localCnt[kRanks]{};
            if (end > beg) {
                GlobalTensor<int32_t> destGm;
                destGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(destAddr));
                auto tile = ub_[0U].ReinterpretCast<int32_t>();
                auto* tp = reinterpret_cast<__ubuf__ const int32_t*>(tile.GetPhyAddr());
                auto* outPtr = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kRedScanOutUb].GetPhyAddr());
                for (uint32_t off = beg; off < end; off += kScanChunkRows) {
                    const uint32_t n = (end - off < kScanChunkRows) ? (end - off) : kScanChunkRows;
                    Fence<HardEvent::S_MTE2>(EVENT_ID6);
                    DataCopyPad(tile, destGm[3U * off], {1U, n * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
                    Fence<HardEvent::MTE2_S>(EVENT_ID6);
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint32_t owner = uint32_t(tp[3U * i]);
                        const uint32_t tok = uint32_t(tp[3U * i + 1U]);
                        const uint32_t k = uint32_t(tp[3U * i + 2U]);
                        const uint32_t packed = ((off + i) << 12U) | (tok << 3U) | k;
                        if (localCnt[owner] == kScanCompactStride) {
                            Fence<HardEvent::S_MTE3>(EVENT_ID6);
                            auto slice = ub_[kRedScanOutUb + owner * kScanCompactStride * 4U].ReinterpretCast<uint32_t>();
                            DataCopy(Gm<uint32_t>(base_ + ScanDataOff(bank_, owner, r) + uint64_t(flushed[owner]) * 4ULL, true),
                                     slice, kScanCompactStride);
                            Fence<HardEvent::MTE3_S>(EVENT_ID6);
                            flushed[owner] += kScanCompactStride;
                            localCnt[owner] = 0U;
                        }
                        outPtr[owner * kScanCompactStride + localCnt[owner]++] = packed;
                    }
                }
                Fence<HardEvent::S_MTE3>(EVENT_ID6);
                for (uint32_t o = 0; o < kRanks; ++o) {
                    const uint32_t lc = localCnt[o];
                    const uint32_t totalC = flushed[o] + lc;
                    cntPtr[o] = uint16_t(totalC);
                    if (lc == 0U) continue;
                    const uint32_t aligned = (lc + 7U) & ~7U;
                    auto slice = ub_[kRedScanOutUb + o * kScanCompactStride * 4U].ReinterpretCast<uint32_t>();
                    if (totalC <= kScanCompactStride) {
                        DataCopy(Gm<uint32_t>(base_ + ScanCompactOff(bank_, o, r), true), slice, aligned);
                    } else {
                        DataCopy(Gm<uint32_t>(base_ + ScanDataOff(bank_, o, r) + uint64_t(flushed[o]) * 4ULL, true),
                                 slice, aligned);
                    }
                }
                Fence<HardEvent::MTE3_S>(EVENT_ID6);
            }
            meta64[4U] = epoch_;
            Fence<HardEvent::S_MTE3>(EVENT_ID6);
            DataCopy(Gm<uint64_t>(base_ + ScanMetaOff(bank_, r), true), metaBuf, 8U);
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
        }

        GlobalTensor<int32_t> plansGm;
        plansGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(planAddr));
        GlobalTensor<uint16_t> outputGm;
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(outputAddr));

        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        auto outEl = ub_[kRedOutUb].ReinterpretCast<Pair8Reduce::Element>();
        auto planBuf = ub_[kRedPlanUb].ReinterpretCast<int32_t>();
        auto weights = ub_[kRedPlanUb + 32U].ReinterpretCast<float>();

        uint32_t partialW = 0U, finalW = 0U;
        bool directOk = false, stage1Ok = false;

        while (partialW < waves_ || finalW < waves_) {
            if (partialW < waves_) {
                ReadGm(m, base_ + WaveRelayReadyOff(bank_, partialW, rep), kLine, true);
                if (m.GetValue(0U) >= epoch_) {
                    for (uint32_t sub = 0; sub < (kWaveTokens / kReducers); ++sub) {
                        const uint32_t tok = partialW * kWaveTokens + sub * kReducers + r;
                        if (tok < bs_) {
                            Fence<HardEvent::S_MTE2>(EVENT_ID6);
                            DataCopy(planBuf, plansGm[(planPitch_ + tok) * 16U], 16U);
                            Duplicate(accum, 0.0f, kHidden);
                            PipeBarrier<PIPE_V>();
                            Fence<HardEvent::MTE2_S>(EVENT_ID6);
                            const uint32_t relayMask = planBuf.ReinterpretCast<uint32_t>().GetValue(0U) >> 8U;
                            if (relayMask != 0U) {
                                ReduceMask(relayMask, base_ + RelayOff(bank_, tok, 0U), weights);
                                Cast(outEl, accum, RoundMode::CAST_RINT, kHidden);
                                Fence<HardEvent::V_MTE3>(EVENT_ID6);
                                DataCopy(Gm<uint16_t>(base_ + StageOff(bank_, tok), true), outEl.ReinterpretCast<uint16_t>(), kHidden);
                                Fence<HardEvent::MTE3_S>(EVENT_ID6);
                            }
                        }
                    }
                    WriteMarker(m, base_ + PartialDoneOff(bank_, r, partialW), epoch_);
                    ++partialW;
                }
            }
            if (finalW < waves_) {
                if (!directOk) {
                    ReadGm(m, base_ + WaveDirectReadyOff(bank_, finalW, rep), kLine, true);
                    directOk = (m.GetValue(0U) >= epoch_);
                }
                if (directOk && !stage1Ok) {
                    ReadGm(m, base_ + WaveStage1ReadyOff(bank_, finalW, rep), kLine, true);
                    stage1Ok = (m.GetValue(0U) >= epoch_);
                }
                if (directOk && stage1Ok) {
                    for (uint32_t sub = 0; sub < (kWaveTokens / kReducers); ++sub) {
                        const uint32_t tok = finalW * kWaveTokens + sub * kReducers + r;
                        if (tok < bs_) {
                            Fence<HardEvent::S_MTE2>(EVENT_ID6);
                            DataCopy(planBuf, plansGm[tok * 16U], 16U);
                            Duplicate(accum, 0.0f, kHidden);
                            PipeBarrier<PIPE_V>();
                            Fence<HardEvent::MTE2_S>(EVENT_ID6);
                            const uint32_t masks = planBuf.ReinterpretCast<uint32_t>().GetValue(0U);
                            const uint32_t directMask = masks & 255U;
                            const bool needPartial = (masks >> 8U) != 0U;
                            if (directMask != 0U) {
                                ReduceMask(directMask, base_ + DirectOff(bank_, tok, 0U), weights);
                            }
                            if (needPartial) {
                                const uint32_t lane = queue_.Acquire();
                                auto inP = ub_[kRedInputsUb + lane * kRowBytes].ReinterpretCast<uint16_t>();
                                DataCopy(inP, Gm<uint16_t>(base_ + RetOff(bank_, tok), true), kHidden);
                                queue_.Loaded(lane);
                                queue_.WaitLoaded(lane);
                                WeightedAdd(reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr()),
                                            reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(inP.GetPhyAddr()), 1.0f);
                                PipeBarrier<PIPE_V>();
                                queue_.Release(lane);
                            }
                            Cast(outEl, accum, RoundMode::CAST_RINT, kHidden);
                            Fence<HardEvent::V_MTE3>(EVENT_ID6);
                            DataCopy(outputGm[uint64_t(tok) * kRowHidden + column_], outEl.ReinterpretCast<uint16_t>(), ValidWidth());
                            Fence<HardEvent::MTE3_S>(EVENT_ID6);
                        }
                    }
                    ++finalW;
                    directOk = false;
                    stage1Ok = false;
                }
            }
        }
        queue_.Drain();
        WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
    }

    const __gm__ UbxDispatch::CommArgs* args_ = nullptr;
    uint32_t column_ = 0;
    Pair8Reduce::RowQueue queue_;
    LocalTensor<uint8_t> ub_;
    uint64_t base_ = 0ULL;
    uint32_t planPitch_ = 0;
    uint64_t epoch_ = 0ULL;
    uint32_t rank_ = 0U, core_ = 0U, bank_ = 0U, bs_ = 0U, waves_ = 0U;
};
}  // namespace UbxCombine::Pair8Urma
