// Tests the real receive loop against deliberately incomplete/stale snapshots.
// Scalar stand-ins are used for vector gather/expansion and synchronous DMA.
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include <deep_ep/impls/ep/packed_tile4.hpp>
#ifdef DEEPEP_EP16_PACKED_TILE4
constexpr bool packed = true;
#else
constexpr bool packed = false;
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <memory>
#include <vector>
using namespace deep_ep;
using L0 = layout::DispatchLayout<3584, 64, 384, 8, layout::InputMode::Fp8>;
constexpr unsigned n = 23, source = 3, first = source * 64, pitch = L0::kTokenGmStride;
static std::array<std::vector<uint8_t>, 3> banks;
alignas(32) static std::array<std::array<uint8_t, pitch>, n> images;
static std::array<unsigned, n> polls, arrived;
static uint8_t* gm;
using event_t = unsigned;
enum { PIPE_S, PIPE_V, PIPE_MTE2, PIPE_MTE3, EVENT_ID0 = 0, EVENT_ID7 = 7 };
enum class asc_store_l2_cache_mode { NORMAL_FIRST_VICTIM };
enum class asc_load_l2_cache_mode { NORMAL_FIRST_VICTIM };
void asc_sync_notify(unsigned, unsigned, unsigned) {}
void asc_sync_wait(unsigned, unsigned, unsigned) {}
void asc_copy_ub2gm_align(uint8_t* d, const uint8_t* s, unsigned rows, unsigned bytes, asc_store_l2_cache_mode,
                          unsigned ds, unsigned ss)
{
    for (unsigned i = 0; i < rows; ++i) std::memcpy(d + i * ds, s + i * ss, bytes);
}
void asc_copy_gm2ub_align(uint8_t* d, uint8_t* s, unsigned rows, unsigned bytes, unsigned, unsigned, bool,
                          asc_load_l2_cache_mode, unsigned, unsigned)
{
    assert(rows == 1 && bytes == pitch);
    auto offset = uintptr_t(s) - uintptr_t(gm);
    assert(offset % pitch == 0);
    unsigned t = unsigned(offset / pitch) - first;
    assert(t < n && ++polls[t] <= 12);
    auto* packet = images[t].data();
    unsigned mask = 255U;
    // Different orders for different slots force pending compaction and both UB banks.
    unsigned count = (t % 4 == 0) ? 9U : ((t % 3 == 0) ? 3U : 1U);
    for (unsigned i = 0; i < count && arrived[t] != mask; i++) {
        unsigned r = (t + polls[t] + i) % 8U;
        while (arrived[t] & (1U << r)) r = (r + 1) % 8U;
        unsigned o = r * 512, sz = 512;
        if (packed && r == 7 &&
            *reinterpret_cast<uint16_t*>(packet + packed_tile4::kCodeOffset) != packed_tile4::kEscape)
            sz = 128;
        std::memcpy(s + o, packet + o, sz);
        arrived[t] |= 1U << r;
    }
    std::memcpy(d, s, bytes);
}
namespace deep_ep {
template <class L>
struct WorkspaceCleanup {
    bool step()
    {
        return false;
    }
#include "actual_reset.inc"
};
void ep16_count_unready_probes_vf(uint32_t* out, uint32_t* values, unsigned rows, unsigned blocks, unsigned stride,
                                  uint16_t shift)
{
    for (unsigned r = 0; r < rows; r++) {
        out[8 * r] = 0;
        for (unsigned i = 0; i < blocks; i++) out[8 * r] += values[r * stride + (i << shift)] == kEp16TokenSentinel;
    }
}
template <class L>
void ep16_expand_batch_vf(uint8_t* p, uint32_t*, uint32_t* ready, uint32_t* rows, uint32_t* meta, unsigned count,
                          unsigned rank, bool unique)
{
    for (unsigned i = 0; i < count; i++) {
        auto row = layout::TokenLayout<>(3584, L::kInputMode, p + ready[i * 8 + 1] * L::kTokenUbStride);
        unsigned id = row.template get_global_id_ptr<uint32_t>()[0];
        assert(id >= first && id < first + n);
        assert(arrived[id - first] == (255U));
        auto* ids = row.template get_expert_ids_ptr<uint16_t>();
        auto* ord = row.template get_expert_ordinals_ptr<uint16_t>();
        unsigned found = 0;
        for (unsigned k = 0; k < 8; k++) {
            if (!unique) rows[i * 8 + k] = UINT32_MAX;
            if (ids[k] / 24U != rank) continue;
            assert(ids[k] == 0U);
            if (unique) {
                rows[i * 8] = ord[k];
                rows[i * 8 + 1] = k;
            } else
                rows[i * 8 + k] = ord[k];
            meta[(i * 8 + k) * 8] = id / 64;
            meta[(i * 8 + k) * 8 + 1] = id % 64;
            meta[(i * 8 + k) * 8 + 2] = k;
            ++found;
        }
        assert(found && (!unique || found == 1));
    }
}
#include "actual_receiver.inc"
}  // namespace deep_ep
int main()
{
    auto ub = std::make_unique<L0::ReceiverUBLayout>();
    WorkspaceCleanup<L0> clean;
    alignas(32) uint32_t reset[L0::kTokenProbeCount * 8];
    std::fill_n(reset, L0::kTokenProbeCount * 8, kEp16TokenSentinel);
    for (auto& bank : banks) bank.resize((first + n) * pitch, 0x6d);
    for (unsigned gen = 0; gen < 9; gen++) {
        gm = banks[gen % 3].data();
        polls.fill(0);
        arrived.fill(0);
        unsigned q = 0;
        std::vector<std::array<unsigned, 3>> keys;
        for (unsigned t = 0; t < n; t++) {
            auto* pf = images[t].data();
            for (unsigned j = 0; j < pitch; j++) pf[j] = uint8_t((gen * 13 + t * 7 + j) % 119);
            auto packet = layout::TokenLayout<>(3584, L0::kInputMode, pf);
            uint32_t ids[8], ords[8];
            for (unsigned k = 0; k < 8; k++) {
                bool here = t % 8 != 0 || k == 0;
                ids[k] = here ? 0 : (k == 7 ? 65535 : 24 + k);
                ords[k] = here ? q++ : (k == 7 ? 65535 : t);
                packet.get_expert_ids_ptr<uint16_t>()[k] = ids[k];
                packet.get_expert_ordinals_ptr<uint16_t>()[k] = ords[k];
                if (here) keys.push_back({source, t, k});
            }
            auto* h = packet.get_global_id_ptr<uint32_t>();
            h[0] = first + t;
            h[1] = t % 8 ? 1U : 2U;
            h[2] = 0;
            if (packed) packed_tile4::encode(reinterpret_cast<uint16_t*>(pf + packed_tile4::kCodeOffset), ids, ords);
            ub->pending[t] = first + (t * 7 + gen) % n;
            // Reuse a bank still containing older data, after the real retired-slot reset.
            auto slot = layout::TokenLayout<>(3584, L0::kInputMode, gm + (first + t) * pitch);
            clean.reset_token(slot, reinterpret_cast<uint8_t*>(reset));
        }
        std::vector<uint8_t> x(q * 3584, 0xcd), sf(q * 112, 0xcd);
        std::vector<uint32_t> meta(q * 3, ~0U);
        ep16_receive_full_packets<L0>(x.data(), sf.data(), reinterpret_cast<uint8_t*>(meta.data()), 0,
                                      layout::GmTokenBuffer<L0>(gm, 16, 64), n, ub.get(), clean);
        for (unsigned i = 0; i < q; ++i) {
            auto key = keys[i];
            auto* f = images[key[1]].data();
            assert(!memcmp(x.data() + i * 3584, f, 3584));
            assert(!memcmp(sf.data() + i * 112, f + 3584, 112));
            assert(std::equal(key.begin(), key.end(), meta.begin() + i * 3));
        }
        assert(*std::max_element(polls.begin(), polls.end()) > 1);
    }
}
