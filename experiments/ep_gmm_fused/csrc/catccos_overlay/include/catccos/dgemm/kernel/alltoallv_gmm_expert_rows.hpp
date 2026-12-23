/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef CATCCOS_DGEMM_KERNEL_ALLTOALLV_GMM_EXPERT_ROWS_HPP
#define CATCCOS_DGEMM_KERNEL_ALLTOALLV_GMM_EXPERT_ROWS_HPP

#include "catlass/gemm/block/block_mmad.hpp"
#include "catccos/catccos.hpp"
#include "catccos/dgemm/forward_stage_schedule.hpp"

namespace Catccos::DGemm::Kernel::ExpertRows {

struct Span {
    uint32_t rows;
    uint32_t inputRow;
    uint32_t outputRow;
};

// A tile is a borrowed interval of one expert's source spans. K panels reuse
// the first span and both copy engines see precisely the same logical rows.
// Every source has the same verified count for this expert and the
// same in-batch offset. A tile can start at any row in this progression.
struct StridedRows {
    uint32_t run, input, output, inputStride, outputStride;
};

struct RowWindow {
    const Span* next;
    uint32_t skip;
    uint32_t rows;
    const StridedRows* direct{nullptr};
    uint32_t peer{0};

    CATLASS_DEVICE uint32_t NextOutput() const
    {
        return direct ? direct->output + peer * direct->outputStride + skip : next->outputRow + skip;
    }

    CATLASS_DEVICE Span Take()
    {
        Span part;
        if (direct) {
            part = {direct->run, direct->input + peer * direct->inputStride,
                    direct->output + peer * direct->outputStride};
            ++peer;
        } else {
            part = *next++;
        }
        part.inputRow += skip;
        part.outputRow += skip;
        part.rows = Min(part.rows - skip, rows);
        rows -= part.rows;
        skip = 0;
        return part;
    }
};

// One cursor per AIC and per (round, expert). Keep the start of the
// current span, not the end of the last tile: N tiles can share M rows.
struct SliceCursor {
    uint32_t index{0};
    uint32_t base{0};
};

template <uint32_t MaxSources>
struct RowMap {
    Span spans[MaxSources];
    StridedRows direct{};

    CATLASS_DEVICE RowWindow Arithmetic(uint32_t first, uint32_t rows) const
    {
        return {nullptr, first % direct.run, rows, &direct, first / direct.run};
    }


    template <class Scheduler>
    CATLASS_DEVICE uint32_t ReadExpert(Scheduler& scheduler, uint32_t expert, uint32_t stage, uint32_t stageRows)
    {
        const uint32_t ranks = scheduler.problemShape.rankSize();
        uint32_t count = 0;
        uint32_t total = 0;
        for (uint32_t peer = 0; peer < ranks; ++peer) {
            const auto index = Scheduler::TableIndex(expert, peer);
            const uint32_t rows = scheduler.commContext.tokenNumList[index];
            if (rows != 0) {
                const uint32_t inputRow = (stage * ranks + peer) * stageRows +
                    static_cast<uint32_t>(scheduler.commContext.tokenOffsetList[index]);
                const uint32_t outputRow = static_cast<uint32_t>(scheduler.outputOffsetList[index] +
                    scheduler.commContext.inGroupOffsetList[index]);
                spans[count++] = {rows, inputRow, outputRow};
                total += rows;
            }
        }
        return total;
    }

    // With M_SPLIT == 1 this AIC's strided tasks have nondecreasing first.
    // Take() consumes a copy of the returned window, never this cursor.
    CATLASS_DEVICE RowWindow SliceFrom(uint32_t first, uint32_t rows, SliceCursor& cursor) const
    {
        if (direct.run) return Arithmetic(first, rows);
        uint32_t i = cursor.index;
        uint32_t skip = first - cursor.base;
        while (skip >= spans[i].rows) {
            skip -= spans[i].rows;
            ++i;
        }
        cursor.index = i;
        cursor.base = first - skip;
        return {spans + i, skip, rows};
    }

    CATLASS_DEVICE RowWindow Slice(uint32_t first, uint32_t rows) const
    {
        if (direct.run) return Arithmetic(first, rows);
        const Span* part = spans;
        while (first >= part->rows) {
            first -= part->rows;
            ++part;
        }
        return {part, first, rows};
    }
};

// Each AIC processes windows sequentially. The output prefix is built once
// from real [source,expert] counts. Only one expert's spans are live at a time.
template <class Limits, class Shape>
class ActiveRows {
    static constexpr uint32_t Sources = Limits::RANK_SIZE_LIMIT;
    static constexpr uint32_t Experts = Limits::LOCAL_EXPERT_NUM_LIMIT;
    static constexpr uint32_t Words = (Sources + 31) / 32;
    static constexpr uint32_t Entries = 4096 / sizeof(uint32_t);

    uint32_t ends[Entries]; // Exclusive ends, in [expert,source] order.
    uint32_t pending[Experts][Words]{};
    uint32_t consumed[Sources]{};
    uint32_t headRows[Experts];
    uint32_t used[Sources]{};
    uint32_t ranks, groups, words, loops{0}, width{0};
    ForwardStageWindow window;

    CATLASS_DEVICE uint32_t Start(uint32_t index) const
    {
        return index ? ends[index - 1] : 0;
    }

    CATLASS_DEVICE void Advance(uint32_t peer, uint32_t first)
    {
        for (uint32_t e = first; e < groups; ++e) {
            const uint32_t index = e * ranks + peer;
            if (ends[index] != Start(index)) {
                pending[e][peer / 32] |= 1U << (peer % 32);
                return;
            }
        }
    }

    // Only exact equality of the complete [source,expert] receive table
    // permits strided addressing. Similar totals or labels do not suffice.
    bool regular{true};
    bool packForward{false};
    uint64_t starts[Experts];
    uint64_t roundBegin{0};
    uint32_t firstExpert{0};

    CATLASS_DEVICE uint32_t Regular(RowMap<Sources>& map, uint32_t expert, uint32_t slot,
                                    uint32_t pitch, uint32_t begin, uint32_t peers,
                                    uint32_t localBegin, uint32_t localCount) const
    {
        const uint32_t index = expert * ranks;
        const uint32_t base = Start(index);
        const uint32_t perSource = ends[index] - base;
        const uint64_t edge = starts[expert];
        const uint64_t start = Max(edge, roundBegin);
        const uint64_t stop = Min(edge + perSource, roundBegin + width);
        if (start >= stop) return 0;
        const uint32_t rows = static_cast<uint32_t>(stop - start);
        const uint32_t input = (slot * ranks + begin) * pitch + static_cast<uint32_t>(start - roundBegin);
        const uint32_t output = base + begin * perSource + static_cast<uint32_t>(start - edge);
        const uint32_t skipped = localCount ? headRows[expert] : 0;
        if (!skipped) {
            map.direct = {rows, input, output, pitch, perSource};
            return rows * peers;
        }
        // A local preview may punch a hole through the middle of a peer
        // range, including the interior of a single source. Emit only the
        // survivors for this expert in round zero.
        uint32_t skip = skipped, count = 0;
        map.direct.run = 0;
        for (uint32_t p = 0; p < peers; ++p) {
            const uint32_t done = p >= localBegin && p < localBegin + localCount ? Min(skip, rows) : 0;
            skip -= done;
            if (done != rows) {
                map.spans[count++] = {rows - done, input + p * pitch + done, output + p * perSource + done};
            }
        }
        return rows * peers - skipped;
    }

    ForwardResident resident{};
    uint32_t residentRound{0};
    uint32_t lastExpert{0};

    CATLASS_DEVICE void InitResident(const Shape& shape)
    {
        loops = resident.Rounds();
        packForward = resident.PackForward(shape.n(), shape.k());
        // The verified arithmetic path skips the [expert,peer] table.
        // For other inputs build exactly one prefix per entry, as in G.
        if (resident.Closed()) {
            const uint32_t first = shape.rankIdx() * groups;
            const uint32_t origin = resident.Prefix(first);
            for (uint32_t e = 0; e < groups; ++e) {
                starts[e] = resident.Prefix(first + e) - origin;
                const uint32_t rows = resident.Prefix(first + e + 1) - resident.Prefix(first + e);
                if (e) ends[e * ranks - 1] = static_cast<uint32_t>(starts[e]) * ranks;
                ends[e * ranks] = static_cast<uint32_t>(starts[e]) * ranks + rows;
            }
            return;
        }
        uint32_t total = 0;
        for (uint32_t e = 0; e < groups; ++e) {
            uint32_t first = 0;
            for (uint32_t p = 0; p < ranks; ++p) {
                const uint32_t rows = shape.globalTokensPerLocalExpert(p, e);
                if (!p) first = rows;
                else if (rows != first) regular = false;
                total += rows;
                ends[e * ranks + p] = total;
            }
        }
    }

    CATLASS_DEVICE uint32_t ResidentMap(RowMap<Sources>& map, uint32_t expert,
                                       uint32_t begin, uint32_t peers,
                                       uint32_t localBegin, uint32_t localCount) const
    {
        const uint32_t round = residentRound;
        const uint32_t group = round < resident.head ? 0U : resident.First(round);
        const uint32_t index = expert * ranks;
        const uint32_t skip = expert < resident.head && localCount ? headRows[expert] : 0;
        if (packForward && round >= resident.head) {
            const uint32_t base = Start(index);
            const uint32_t n = ends[index] - base;
            const uint32_t total = n * peers;
            // One contiguous input and output window. Each K panel
            // can cross source boundaries with a single ND-to-NZ copy.
            map.direct = {total, resident.PackedSingle(round, begin, n),
                          base + begin * n, total, total};
            return total;
        }
        if (packForward && round < resident.head) {
            const uint32_t base = Start(index);
            const uint32_t n = ends[index] - base;
            const uint32_t before = static_cast<uint32_t>(starts[expert]);
            if (!localCount) {
                // Preview sees exactly the local peers and their MTE stripe.
                map.direct = {n, resident.PackedLocal(0U, before), base + begin * n,
                              resident.Stride(round), n};
                return n * peers;
            }
            map.direct.run = 0;
            uint32_t count = 0;
            // Previous remote nodes in one span. Local preview reserves
            // all complete M tiles, possibly ending inside a source.
            if (localBegin) {
                map.spans[count++] = {localBegin * n, resident.PackedRemote(round, 0U, n), base};
            }
            for (uint32_t i = skip / n; i < localCount; ++i) {
                const uint32_t done = i * n < skip ? skip - i * n : 0U;
                map.spans[count++] = {n - done, resident.PackedLocal(i, before + done),
                                      base + (localBegin + i) * n + done};
            }
            const uint32_t after = localBegin + localCount;
            if (after < peers) {
                map.spans[count++] = {(peers - after) * n,
                                      resident.PackedRemote(round, localBegin, n), base + after * n};
            }
            return peers * n - skip;
        }
        if (regular && !skip) {
            const uint32_t base = Start(index);
            const uint32_t n = ends[index] - base;
            const uint32_t before = resident.Closed()
                ? static_cast<uint32_t>(starts[expert] - starts[group])
                : (base - Start(group * ranks)) / ranks;
            map.direct = {n, resident.Address(begin, round, before), base + begin * n,
                          resident.Stride(round), n};
            return n * peers;
        }
        uint32_t remaining = skip, count = 0, total = 0;
        map.direct.run = 0;
        for (uint32_t p = begin; p < begin + peers; ++p) {
            const uint32_t i = regular ? index : index + p;
            const uint32_t first = Start(i);
            const uint32_t n = ends[i] - first;
            const uint32_t done = p >= localBegin && p < localBegin + localCount ? Min(remaining, n) : 0;
            remaining -= done;
            if (done == n) continue;
            uint32_t before = 0;
            if (regular) {
                before = (first - Start(group * ranks)) / ranks;
            } else {
                // Up to three prior experts in the head or one in a pair.
                for (uint32_t e = group; e < expert; ++e) {
                    const uint32_t prev = e * ranks + p;
                    before += ends[prev] - Start(prev);
                }
            }
            const uint32_t out = regular ? first + p * n : first;
            map.spans[count++] = {n - done, resident.Address(p, round, before + done), out + done};
            total += n - done;
        }
        return total;
    }

public:
    // Keep host workspace allocation and device dispatch on the same predicate.
    CATLASS_HOST_DEVICE static bool Fits(uint32_t p, uint32_t g)
    {
        return p > 0 && p <= Sources && g > 0 && g <= Experts && g <= Entries / p;
    }

    CATLASS_DEVICE ActiveRows(const Shape& shape, uint32_t pitch, uint32_t first, ForwardResident placement = {})
        : ranks(shape.rankSize()), groups(shape.localExpertNum()), words((ranks + 31) / 32),
          window(pitch, first)
    {
        resident = placement;
        if (resident.Enabled()) {
            InitResident(shape);
            return;
        }
        uint64_t total = 0, logical[Sources]{};
        for (uint32_t e = 0; e < groups; ++e) {
            uint32_t firstCount = 0;
            for (uint32_t p = 0; p < ranks; ++p) {
                const uint32_t n = shape.globalTokensPerLocalExpert(p, e);
                if (p == 0) firstCount = n;
                else if (n != firstCount) regular = false;
                if constexpr (ForwardGPolicy::Whole) {
                    logical[p] = ForwardGPolicy::Place(logical[p], n, pitch);
                }
                if (p == 0) starts[e] = logical[p];
                logical[p] += n;
                total += n;
                ends[e * ranks + p] = static_cast<uint32_t>(total);
            }
        }
        for (uint32_t p = 0; p < ranks; ++p) {
            loops = Max(loops, ForwardGPolicy::Whole ? ForwardGPolicy::Rounds(logical[p], pitch)
                                                    : window.Count(static_cast<uint32_t>(logical[p])));
            if (!regular) Advance(p, 0);
        }
        // Send-only rounds still participate in every local slot credit.
        for (uint32_t d = 0; d < shape.epSize(); ++d) {
            uint64_t send = 0;
            for (uint32_t e = 0; e < groups; ++e) {
                const uint32_t n = shape.localTokensPerExpert(d, e);
                if constexpr (ForwardGPolicy::Whole) send = ForwardGPolicy::Place(send, n, pitch);
                send += n;
            }
            loops = Max(loops, ForwardGPolicy::Whole ? ForwardGPolicy::Rounds(send, pitch)
                                                    : window.Count(static_cast<uint32_t>(send)));
        }
    }

    CATLASS_DEVICE bool RegularRoute() const { return regular; }
    CATLASS_DEVICE uint32_t GetCommLoops() const { return loops; }

    CATLASS_DEVICE void UpdateCommContext(uint32_t round)
    {
        if (resident.Enabled()) {
            residentRound = round;
            firstExpert = resident.First(round);
            lastExpert = resident.Last(round);
            return;
        }
        width = window.Rows(round);
        roundBegin = ForwardGPolicy::Whole ? uint64_t(round) * window.slotRows : window.Start(round);
        if (!regular) {
            for (uint32_t p = 0; p < ranks; ++p) used[p] = 0;
        } else if constexpr (ForwardGPolicy::Continuous) {
            // Startup preview and the first normal pass both use round zero.
            // The cursor advances only past experts wholly before this batch.
            while (firstExpert < groups) {
                const uint32_t index = firstExpert * ranks;
                if (starts[firstExpert] + (ends[index] - Start(index)) > roundBegin) break;
                ++firstExpert;
            }
        }
    }

    CATLASS_DEVICE uint32_t FirstExpert() const { return firstExpert; }
    CATLASS_DEVICE bool InBatch(uint32_t expert, bool preview = false) const
    {
        if (resident.Enabled()) return expert < (preview ? resident.head : lastExpert);
        return !regular || starts[expert] < roundBegin + width;
    }

    // Preview only complete local M tiles from the first, already received,
    // local stripe. The normal pass updates pending[] and consumed[] exactly
    // once. used[] is reset before that pass and headRows excludes duplicates.
    CATLASS_DEVICE uint32_t Preview(RowMap<Sources>& map, uint32_t expert, uint32_t begin,
                                    uint32_t peers, uint32_t pitch, uint32_t tile,
                                    uint32_t minTiles = 1)
    {
        uint32_t count = 0, total = 0;
        if (resident.Enabled()) {
            total = ResidentMap(map, expert, begin, peers, 0, 0);
            headRows[expert] = total / tile * tile;
            return headRows[expert];
        }
        if (regular) {
            total = Regular(map, expert, 0, pitch, begin, peers, 0, 0);
            headRows[expert] = total / tile >= minTiles ? total / tile * tile : 0U;
            return headRows[expert];
        }
        map.direct.run = 0;
        for (uint32_t p = begin; p < begin + peers; ++p) {
            const uint32_t index = expert * ranks + p;
            const uint32_t out = Start(index);
            if (ForwardGPolicy::Whole && ForwardGPolicy::Defer(used[p], ends[index] - out, width)) {
                used[p] = width;  // No later expert on this edge belongs to this preview.
                continue;
            }
            const uint32_t take = Min(ends[index] - out, width - used[p]);
            if (take == 0) continue;
            map.spans[count++] = {take, p * pitch + used[p], out};
            total += take;
            used[p] += take;
        }
        headRows[expert] = total / tile >= minTiles ? total / tile * tile : 0U;
        return headRows[expert];
    }

    // Call once per expert in increasing order. A source that filled its
    // current window stays pending for the next window, including at a cut.
    CATLASS_DEVICE uint32_t Emit(RowMap<Sources>& map, uint32_t expert, uint32_t slot, uint32_t pitch,
                                 uint32_t localBegin = 0, uint32_t localCount = 0)
    {
        uint32_t count = 0, total = 0;
        if (resident.Enabled()) return ResidentMap(map, expert, 0, ranks, localBegin, localCount);
        if (regular) return Regular(map, expert, slot, pitch, 0, ranks, localBegin, localCount);
        map.direct.run = 0;
        uint32_t skip = localCount ? headRows[expert] : 0;
        for (uint32_t word = 0; word < words; ++word) {
            uint32_t bits = pending[expert][word];
            while (bits != 0) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(bits));
                bits &= bits - 1;
                const uint32_t p = 32 * word + bit;
                if (used[p] == width) continue;
                const uint32_t index = expert * ranks + p;
                const uint32_t out = Start(index) + consumed[p];
                const uint32_t left = ends[index] - out;
                if (ForwardGPolicy::Whole && ForwardGPolicy::Defer(used[p], left, width)) continue;
                const uint32_t take = Min(left, width - used[p]);
                const uint32_t done = p >= localBegin && p < localBegin + localCount ? Min(skip, take) : 0;
                skip -= done;
                if (done != take) {
                    map.spans[count++] = {take - done, (slot * ranks + p) * pitch + used[p] + done, out + done};
                    total += take - done;
                }
                used[p] += take;
                if (take == left) {
                    consumed[p] = 0;
                    pending[expert][word] &= ~(1U << bit);
                    Advance(p, expert + 1);
                } else {
                    consumed[p] += take;
                }
            }
        }
        return total;
    }
};

struct Input {
    __gm__ bfloat16_t* base;
    RowWindow window;
    uint32_t stride;
    uint32_t column;
    uint32_t columns;
};

template <class Coord, class Shape>
CATLASS_DEVICE Input GetTile(const Input& input, const Coord& coord, const Shape& shape)
{
    // BlockMmad's GM A prefetch selects K slabs; M already describes one tile.
    return {input.base, input.window, input.stride,
            input.column + static_cast<uint32_t>(tla::get<1>(coord)), static_cast<uint32_t>(tla::get<1>(shape))};
}

struct GatherToL1 {
    template <class L1Tensor>
    CATLASS_DEVICE void operator()(const L1Tensor& dst, const Input& input) const
    {
        AscendC::GlobalTensor<bfloat16_t> gm;
        gm.SetGlobalBuffer(input.base);
        // RowMajor BF16 -> zN, matching Ascend950 CATLASS GM-to-L1. One
        // logical M-row in this K panel starts on a full 32-byte C0 boundary.
        AscendC::Nd2NzParams copy{};
        copy.ndNum = 1;
        copy.dValue = input.columns;
        copy.srcDValue = input.stride;
        copy.dstNzC0Stride = tla::get<1, 1>(dst.stride()) / 16;
        copy.dstNzNStride = tla::get<0, 0>(dst.stride()) / 16;
        uint32_t row = 0;
        auto window = input.window;
        while (window.rows != 0) {
            const auto part = window.Take();
            copy.nValue = part.rows;
            const auto l1Offset = dst.layout()(tla::MakeCoord(row, 0U));
            AscendC::DataCopy(dst.data()[l1Offset],
                              gm[uint64_t(part.inputRow) * input.stride + input.column], copy);
            row += part.rows;
        }
    }
};

struct Output {
    __gm__ bfloat16_t* base;
    RowWindow window;
    uint32_t stride;
    uint32_t column;
    uint32_t columns;
};

struct ScatterFromL0C {
    template <class L0Tensor>
    CATLASS_DEVICE void operator()(const Output& output, const L0Tensor& src) const
    {
        AscendC::GlobalTensor<bfloat16_t> gm;
        gm.SetGlobalBuffer(output.base);
        AscendC::DataCopyCO12DstParams copy{};
        copy.nSize = output.columns;
        copy.dstStride = output.stride;
        copy.srcStride = tla::get<1, 1>(src.stride()) / tla::get<0, 0>(src.stride());
        copy.quantPre = QuantMode_t::F322BF16;
        copy.nz2ndEn = true;
        copy.unitFlag = 0;
        AscendC::SetFixpipeNz2ndFlag(1, 1, 1);
        uint32_t row = 0;
        auto window = output.window;
        while (window.rows != 0) {
            const auto part = window.Take();
            uint32_t rows = part.rows;
            if (ForwardGPolicy::Continuous && window.direct &&
                window.direct->run == window.direct->outputStride) {
                rows += window.rows;
                window.rows = 0;
            } else {
                while (window.rows != 0 && window.NextOutput() == part.outputRow + rows) {
                    rows += window.Take().rows;
                }
            }
            copy.mSize = rows;
            const auto l0Offset = src.layout()(tla::Add(src.coord(), tla::MakeCoord(row, 0U)));
            AscendC::DataCopy(gm[uint64_t(part.outputRow) * output.stride + output.column],
                              src.data()[l0Offset], copy);
            row += rows;
        }
    }
};

template <class OriginalCopy>
struct TileCopy : OriginalCopy {
    template <class Tensor> using CopyGmToL1A = GatherToL1;
    template <class Tensor> using CopyL0CToDst = ScatterFromL0C;
};

template <class OriginalBlock>
using Block = Catlass::Gemm::Block::BlockMmadTla<
    Catlass::Gemm::MmadPingpong<typename OriginalBlock::ArchTag, false>,
    typename OriginalBlock::L1TileShape, typename OriginalBlock::L0TileShape,
    typename OriginalBlock::ElementA, typename OriginalBlock::ElementB,
    typename OriginalBlock::ElementC, void, TileCopy<typename OriginalBlock::TileCopy>>;

}  // namespace Catccos::DGemm::Kernel::ExpertRows

#endif
