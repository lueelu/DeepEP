// Copyright (c) 2026, Lu Lu
#pragma once
#include <shmem.h>
#include <ubx/kernels/combine_payload_probe.h>

namespace UbxCombine::UrmaPayload {
using namespace AscendC;
using PayloadProbe::payloadBytes;
// The physical row in the common mailbox keeps its ordinary BF16/FP16 bits.
// Withhold one encoded witness until all bytes (and any escape record) are visible.
constexpr uint32_t commitOffset = payloadBytes - PayloadProbe::fragmentBytes + PayloadProbe::witness;
constexpr uint32_t commitSource = payloadBytes + 32U;
constexpr uint32_t ringRows = 32U, scratchBytes = Pair8Layout::udmaScratchBytes;
constexpr uint64_t stageBase = deep_ep::kEp16CombineUrmaBase + Pair8Layout::dafStageOffset;
static_assert(scratchBytes >= 3U * 64U);
static_assert(commitSource + 32U <= Pair8Layout::mailboxBytes);
static_assert(Pair8Layout::dafStageOffset + 56ULL * ringRows * Pair8Layout::mailboxBytes <=
              deep_ep::kEp16CombineUrmaBytes);

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
inline constexpr aclshmemx_udma_op_config_t bodyOrder{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t commitOrder{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_SO};
#endif

class Writer {
public:
    __aicore__ inline void Init(uint64_t symmetric, uint32_t core, uint32_t peer, uint32_t qp,
                               LocalTensor<uint8_t> scratch)
    {
        // The QP API translates a local symmetric address for the designated peer.
        remote_ = symmetric + uint64_t(peer) * 1024U;
        stage_ = symmetric + stageBase + uint64_t(core) * ringRows * Pair8Layout::mailboxBytes;
        peer_ = peer;
        qp_ = qp;
        scratch_ = scratch;
    }

    __aicore__ inline void Put(uint64_t mailboxOffset, LocalTensor<uint8_t> packet)
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        if (next_ == ringRows) Drain();
        const uint64_t src = stage_ + uint64_t(next_++) * Pair8Layout::mailboxBytes;
        const uint64_t dst = remote_ + mailboxOffset;
        auto record = packet[payloadBytes].ReinterpretCast<uint32_t>();
        PayloadProbe::Encode(reinterpret_cast<__ubuf__ uint32_t*>(packet[PayloadProbe::witness].GetPhyAddr()),
                             reinterpret_cast<__ubuf__ uint32_t*>(record.GetPhyAddr()));
        UbxTransport::Sync<HardEvent::V_S>(7);
        auto gate = packet[commitOffset].ReinterpretCast<uint32_t>();
        packet[commitSource].ReinterpretCast<uint32_t>().SetValue(0, gate.GetValue(0));
        gate.SetValue(0, 0);
        const bool escaped = record.GetValue(0) != 0U;
        UbxTransport::Sync<HardEvent::S_MTE3>(7);
        GlobalTensor<uint8_t> staging;
        staging.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(src));
        staging.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(staging, packet, commitSource + 32U);
        UbxTransport::Sync<HardEvent::MTE3_S>(7);
        auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(scratch_.GetPhyAddr());
        aclshmemx_submit_state_t batch{};
        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, bodyOrder>(
            reinterpret_cast<__gm__ uint8_t*>(dst), reinterpret_cast<__gm__ uint8_t*>(src), scratch,
            payloadBytes, peer_, qp_, EVENT_ID5, aclshmemx_defer_t(batch));
        if (escaped)
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, bodyOrder>(
                reinterpret_cast<__gm__ uint8_t*>(dst + PayloadProbe::footer),
                reinterpret_cast<__gm__ uint8_t*>(src + payloadBytes), scratch,
                32U, peer_, qp_, EVENT_ID5, aclshmemx_defer_t(batch));
        // Same PE, QP, scratch and type across the entire batch. SO orders this
        // aligned payload word after the earlier RO body and optional footer.
        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, commitOrder>(
            reinterpret_cast<__gm__ uint8_t*>(dst + commitOffset),
            reinterpret_cast<__gm__ uint8_t*>(src + commitSource), scratch,
            sizeof(uint32_t), peer_, qp_, EVENT_ID5, aclshmemx_submit_t(batch));
#endif
    }

    __aicore__ inline void Drain()
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        if (next_) aclshmemx_udma_qp_quiet(peer_, qp_);
        next_ = 0;
#endif
    }

private:
    LocalTensor<uint8_t> scratch_;
    uint64_t stage_ = 0, remote_ = 0;
    uint32_t peer_ = 0, qp_ = 0, next_ = 0;
};
}  // namespace UbxCombine::UrmaPayload
