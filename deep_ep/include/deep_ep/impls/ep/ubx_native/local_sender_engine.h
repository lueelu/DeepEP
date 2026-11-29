// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/* 功能：准备机内发送任务并按输入步长读取 scales。I/O 适配器负责 MTE 搬运和同步。 */
#ifndef DEEPEP_UBX_NATIVE_LOCAL_SENDER_ENGINE_H
#define DEEPEP_UBX_NATIVE_LOCAL_SENDER_ENGINE_H
#include <deep_ep/impls/ep/ubx_native/local_sender_plan.h>
#include <deep_ep/impls/ep/ubx_native/sender_profile.h>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UBX_NATIVE_LOCAL_INLINE __aicore__ inline
#else
#define DEEPEP_UBX_NATIVE_LOCAL_INLINE inline
#endif
namespace deep_ep { namespace ubx_native {
// 一个任务对应一个本地专家；路由槽位由向量规划器筛选，目标身份始终是原始source_rank。
template <class IO, class Trace>
DEEPEP_UBX_NATIVE_LOCAL_INLINE void IssueLocalTask(IO& io, uint32_t task, Trace& trace) {
    trace.Mark(profile::SendDescriptorBegin,task);
    const uint32_t slot=io.Load32(kLocalTaskOffset+task*4U);
    const uint32_t token=slot/kTopK,k=slot%kTopK;
    const uint32_t tokenBuffer=io.Load32(kLocalSendBuffers+task*4U);
    const uint64_t target=io.Load64(kLocalSendTargets+task*8U);
    trace.Mark(profile::SendDescriptorEnd,task);
    // 源UB与目标GM的八片连续，一次搬出4096 B；保留片内payload/Flag布局和逐槽复用依赖。
    trace.Mark(profile::SendTokenMte3Begin,task);
    io.Issue(target, tokenBuffer, kLocalSlotBytes, trace, token, k, 0U);
    trace.Mark(profile::SendTokenMte3End,task);
}

// 本核独占token槽；首次初始化及逐槽复用依赖由调用方下发，此处每token只下发4条MTE2。
// hidden前7片由一条带步长搬运跳过Flag；scales只读112 B并在UB显式补16 B零。
template <class IO>
DEEPEP_UBX_NATIVE_LOCAL_INLINE void ReadLocalToken(IO& io, const LocalSenderLaunchArgs& args,
    uint32_t token, uint32_t buffer) {
    constexpr uint32_t fullHidden = kHiddenBytes / kLocalFragmentPayloadBytes;
    constexpr uint32_t hiddenTail = kHiddenBytes % kLocalFragmentPayloadBytes;
    static_assert(fullHidden == 7U && hiddenTail == 224U && kScalePaddingBytes == 16U,
        "local token four-copy layout");
    const uint64_t hidden = args.hidden + uint64_t(token) * kHiddenBytes;
    io.ReadTokenBlocks(hidden, buffer, fullHidden, kLocalFragmentPayloadBytes, kFlagBytes / 32U, 0U);
    io.ReadTokenBlocks(hidden + fullHidden * kLocalFragmentPayloadBytes,
        buffer + fullHidden * kLocalFragmentBytes, 1U, hiddenTail, 0U, 0U);
    io.ReadTokenBlocks(args.scales + uint64_t(token) * args.scaleStride,
        buffer + LocalPayloadOffset(kHiddenBytes), 1U, kScaleBytes, 0U, kScalePaddingBytes);
    io.ReadTokenBlocks(args.weights + uint64_t(token) * kWeightBytes,
        buffer + LocalPayloadOffset(kWeightOffset), 1U, kWeightBytes, 0U, 0U);
}

// 同核相同token的多个专家任务共用一份UB；逐槽复用依赖由MTE2消费，Scalar只在轮末确认完成。
template <class IO, class Trace = NoSenderProfile>
DEEPEP_UBX_NATIVE_LOCAL_INLINE void SendLocalTokens(IO& io, const LocalSenderLaunchArgs& args, uint32_t core, Trace trace = {}) {
    uint64_t mark = trace.Now();
    trace.Point(ProfileLocalBegin, mark);
    // EP32调用方仅提供本rank的BS×K路由，不再叠加全局rank偏移。
    io.ReadVector(args.expertIds,
        kLocalRouteOffset, args.bs * kTopK * 4U);
    // 全部8核读取相同路由，各自在UB分桶并生成本核的完整token任务。
    trace.Add(ProfileTaskRead, mark); mark = trace.Now();
    trace.Point(ProfileLocalRoutesEnd, mark);
    trace.Mark(profile::LocalPlanBegin);
    const uint32_t limit = io.PlanLocal(args.bs, args.rank, core);
    trace.Mark(profile::LocalPlanEnd);
    // peer直接交给Vector；S_V发布任务表，描述计算与Scalar准备首批token重叠。
    io.ReadVector(args.recvBases, kLocalPeerBases, kRanksPerServer * 8U);
    io.PlanAddresses(limit,args.rank,args.bs);
    trace.Add(ProfileGenerate, mark);
    io.BeginTokens();
    uint32_t cursor = 0U;
    if (cursor == limit) { trace.Point(ProfileLocalPrepared, trace.Now()); }
    while (cursor < limit) {
        mark = trace.Now(); trace.Mark(profile::LocalPayloadBegin);
        uint32_t last = UINT32_MAX, unique = 0U, end = cursor;
        for (; end < limit; ++end) {
            const uint32_t token = io.Load32(kLocalTaskOffset + end * 4U) / kTopK;
            if (token == last) { continue; }
            if (unique == kLocalBatchTokens) { break; }
            last = token;
            const uint32_t slot = unique++;
            io.Acquire(slot);
            // 第一批覆盖所有将被复用的槽；同轮后续搬入跳过Flag，padding保持首次零值。
            if(cursor==0U) {
                io.InitializeToken(kLocalTokenOffset + slot * kLocalSlotBytes);
                io.TokenInitReady(slot);
            }
            ReadLocalToken(io, args, token, kLocalTokenOffset + slot * kLocalSlotBytes);
            io.TokenLoaded(slot);
        }
        trace.Mark(profile::LocalPayloadEnd); trace.Add(ProfileBatchRead, mark);
        if (cursor == 0U) { trace.Point(ProfileLocalPrepared, trace.Now()); }
        mark = trace.Now(); trace.Mark(profile::LocalIssueBegin);
        // 地址计算后的通知仅消费一次；首批搬入已下发，此处只等待地址描述就绪。
        if(cursor==0U) {
            trace.Mark(profile::SendAddressWaitBegin);
            io.AddressesReady();
            trace.Mark(profile::SendAddressWaitEnd);
        }
        last = UINT32_MAX; unique = 0U;
        for (uint32_t task = cursor; task < end; ++task) {
            const uint32_t token = io.Load32(kLocalTaskOffset + task * 4U) / kTopK;
            if (last != token) { io.WaitLoad(unique++); last = token; }
            IssueLocalTask(io, task, trace);
            // 同token所有目标共用源槽；最后一条MTE3之后才允许下一token的MTE2覆盖。
            if (task + 1U == end || io.Load32(kLocalTaskOffset + (task + 1U) * 4U) / kTopK != token)
                io.Record(unique - 1U);
        }
        trace.Mark(profile::LocalIssueEnd); trace.Add(ProfilePayloadIssue, mark);
        cursor = end;
    }
    trace.Point(ProfileLocalIssued, trace.Now());
}
}} // namespace deep_ep::ubx_native
#undef DEEPEP_UBX_NATIVE_LOCAL_INLINE
#endif
