// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/* 功能：向量统计本地专家任务量并分桶，按token数受限的蛇形顺序分配给8核。 */
#ifndef DEEPEP_UBX_NATIVE_VECTOR_LOCAL_PLAN_H
#define DEEPEP_UBX_NATIVE_VECTOR_LOCAL_PLAN_H
#include <kernel_operator.h>
#include <deep_ep/impls/ep/ubx_native/local_sender_plan.h>
#include <deep_ep/impls/ep/ubx_native/sync.hpp>
namespace deep_ep { namespace ubx_native {
// 每个token的8个路由命中bit恰占一个byte；以SWAR向量位运算统计0..8个任务。
__aicore__ inline void CountLocalHits(uint32_t bs,
    const AscendC::LocalTensor<uint8_t>& hit,
    const AscendC::LocalTensor<uint8_t>& vectors) {
    const uint32_t lanes = bs < 64U ? 64U : bs;
    const auto count = vectors.ReinterpretCast<uint32_t>();
    const auto shifted = vectors[kLocalVectorBytes].ReinterpretCast<uint32_t>();
    const auto mask = vectors[2U * kLocalVectorBytes].ReinterpretCast<uint32_t>();
    const auto left = vectors[4U * kLocalVectorBytes].ReinterpretCast<uint32_t>();
    AscendC::Duplicate(count, uint32_t(0), lanes);
    AscendC::Duplicate(mask, uint32_t(0x55), lanes);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(count, hit, AscendC::RoundMode::CAST_NONE, bs);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight(shifted, count, uint32_t(1), lanes);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::And(shifted.ReinterpretCast<uint16_t>(), shifted.ReinterpretCast<uint16_t>(),
        mask.ReinterpretCast<uint16_t>(), int32_t(lanes * 2U));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(count.ReinterpretCast<int32_t>(), count.ReinterpretCast<int32_t>(),
        shifted.ReinterpretCast<int32_t>(), lanes);
    AscendC::Duplicate(mask, uint32_t(0x33), lanes);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight(shifted, count, uint32_t(2), lanes);
    AscendC::And(left.ReinterpretCast<uint16_t>(), count.ReinterpretCast<uint16_t>(),
        mask.ReinterpretCast<uint16_t>(), int32_t(lanes * 2U));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::And(shifted.ReinterpretCast<uint16_t>(), shifted.ReinterpretCast<uint16_t>(),
        mask.ReinterpretCast<uint16_t>(), int32_t(lanes * 2U));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(count.ReinterpretCast<int32_t>(), left.ReinterpretCast<int32_t>(),
        shifted.ReinterpretCast<int32_t>(), lanes);
    AscendC::Duplicate(mask, uint32_t(0x0f), lanes);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight(shifted, count, uint32_t(4), lanes);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(count.ReinterpretCast<int32_t>(), count.ReinterpretCast<int32_t>(),
        shifted.ReinterpretCast<int32_t>(), lanes);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::And(count.ReinterpretCast<uint16_t>(), count.ReinterpretCast<uint16_t>(),
        mask.ReinterpretCast<uint16_t>(), int32_t(lanes * 2U));
}

// 返回本核任务数；相同任务量按原token ID稳定排序，同token不跨核，零任务不读入。
__aicore__ inline uint32_t BuildLocalTaskPlan(uint32_t bs, uint32_t rank, uint32_t core,
    const AscendC::LocalTensor<uint8_t>& workspace) {
    const uint32_t n = bs * kTopK, lowerExpert = rank / kRanksPerServer * kRanksPerServer * kExpertsPerRank;
    const auto routes = workspace[kLocalRouteOffset].ReinterpretCast<uint32_t>();
    const auto vectors = workspace[kLocalIndexOffset];
    const auto count = vectors.ReinterpretCast<uint32_t>();
    const auto index = vectors[3U * kLocalVectorBytes].ReinterpretCast<int32_t>();
    const auto tasks = workspace[kLocalTaskOffset].ReinterpretCast<uint32_t>();
    const auto hit = workspace[kLocalMaskOffset], mask = workspace[kLocalMaskOffset + kLocalMaskBytes];
    const uint32_t lanes = bs < 64U ? 64U : bs;
    Sync<AscendC::HardEvent::S_V>();
    AscendC::CreateVecIndex(index, int32_t(0), lanes);
    AscendC::Compares(hit, routes, lowerExpert, AscendC::CMPMODE::GE, n);
    AscendC::Compares(mask, routes, lowerExpert + kRanksPerServer * kExpertsPerRank, AscendC::CMPMODE::LT, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::And(hit.ReinterpretCast<uint16_t>(), hit.ReinterpretCast<uint16_t>(),
        mask.ReinterpretCast<uint16_t>(), int32_t(n / 16U));
    AscendC::PipeBarrier<PIPE_V>();
    CountLocalHits(bs, hit, vectors);
    AscendC::PipeBarrier<PIPE_V>();
    uint32_t ends[kTopK + 1U];
    uint32_t total = 0U;
    for (uint32_t bucket = 0U; bucket <= kTopK; ++bucket) {
        const auto ids = workspace[kLocalBucketOffset + bucket * kLocalVectorBytes].ReinterpretCast<int32_t>();
        AscendC::Compares(mask, count, kTopK - bucket, AscendC::CMPMODE::EQ, lanes);
        AscendC::PipeBarrier<PIPE_V>();
        uint64_t kept = 0U;
        // n=bs，排除为比较对齐补足的lane；每个桶起点固定1 KiB对齐。
        AscendC::GatherMask(ids, index, mask.ReinterpretCast<uint32_t>(), true, bs,
            AscendC::GatherMaskParams{1U, 1U, 8U, 0U}, kept);
        Sync<AscendC::HardEvent::V_S>();
        total += uint32_t(kept); ends[bucket] = total;
        if (bucket != kTopK) { Sync<AscendC::HardEvent::S_V>(); }
    }
    // 只遍历本核最多BS/8个token及各自8个路由bit，任务按token聚合以复用payload。
    uint32_t taskCount = 0U, tokenOrdinal = 0U;
    for (uint32_t row = 0U; row < bs / kLocalCores; ++row) {
        const uint32_t pos = LocalSnakePosition(row, core);
        uint32_t bucket = 0U, first = 0U;
        while (pos >= ends[bucket]) { first = ends[bucket++]; }
        if (bucket == kTopK) { continue; }
        const uint32_t token = workspace[kLocalBucketOffset + bucket * kLocalVectorBytes]
            .ReinterpretCast<uint32_t>().GetValue(pos - first);
        const uint32_t bits = hit.GetValue(token);
        for (uint32_t k = 0U; k < kTopK; ++k) {
            if ((bits & (1U << k)) != 0U) {
                workspace[kLocalTaskTokenOrdinal].ReinterpretCast<uint32_t>().SetValue(taskCount,tokenOrdinal);
                tasks.SetValue(taskCount++, token * kTopK + k);
            }
        }
        ++tokenOrdinal;
    }
    return taskCount;
}
}} // namespace deep_ep::ubx_native
#endif
