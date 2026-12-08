// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205 and 443c0696.
// 唯一 EP16 入口：固定角色分工，管理本核 UB 与 epoch 收尾。
#pragma once
#include <deep_ep/impls/ep/ep16_dispatch/sender.hpp>
#include <deep_ep/impls/ep/ep16_dispatch/receiver.hpp>
namespace deep_ep::ep16_dispatch {

template <uint32_t Capacity, uint32_t UbBytes>
__aicore__ inline void Run(DispatchContext& ctx)
{
    static_assert(kReceiverWorkspaceBytes + kVectorEpochBytes <= UbBytes, "EP16 receiver UB capacity");
    static_assert(kSenderWorkspaceBytes + kVectorEpochBytes <= UbBytes, "EP16 sender UB capacity");
    static_assert(kCapacity == Capacity, "EP16 workspace matches admitted capacity");
    constexpr bool kDedup = deep_ep::EpServerDedupEnabled(Capacity, 16U, true);
    const uint32_t core = ctx.core.index, rank = ctx.view.rank;
    const BankLayout mem(ctx.num_tokens, uint32_t(ctx.window_offset / kWindowBytes), Capacity);
    const uint32_t bytes = IsSender(core) ? kSenderWorkspaceBytes : kReceiverWorkspaceBytes;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, bytes + kVectorEpochBytes);
    const auto w = buffer.Get<uint8_t>();
    VectorEpoch epoch(w[bytes]);
    const uint64_t local = uint64_t(ctx.view.local_ptr());
    const uint64_t epochAddress = local + core * 512U + kEpochOffset;
    epoch.Begin(epochAddress);
    epoch.Prepare();
    Sync<AscendC::HardEvent::V_S>();
    // This protocol refuses epoch exhaustion instead of reusing an old identity.
    EP_DEVICE_ASSERT(w[bytes].ReinterpretCast<uint32_t>().GetValue(0U) != UINT32_MAX);
    if (IsSender(core)) {
        const LocalSenderLaunchArgs args{uint64_t(ctx.expert_ids),
                                         uint64_t(ctx.x),
                                         uint64_t(ctx.input_scales),
                                         uint64_t(ctx.expert_scales),
                                         uint64_t(ctx.view.peer_words),
                                         rank,
                                         mem.bs};
        SendPackets(args, core, mem, w, epoch);
    } else {
        if (core < kCountProducerEnd) {
            PublishCounts<kDedup>(ctx, core, mem, w, epoch);
        } else if (core < kCountRelayEnd) {
            ForwardCounts(ctx, core, mem, w, epoch);
        }
        ReceivePackets<kDedup>(ctx, core, mem, w, epoch);
    }
    // 轮末排空本核 IO，再持久化 epoch；不引入跨核或跨 rank 屏障。
    epoch.Join();
    CopyOutGm(epochAddress, epoch.Values().ReinterpretCast<uint8_t>(), 32U);
    Sync<AscendC::HardEvent::MTE3_S>();
    epoch.ReleaseJoin();
    if (IsSender(core)) epoch.ReleaseInput();
}

}  // namespace deep_ep::ep16_dispatch
