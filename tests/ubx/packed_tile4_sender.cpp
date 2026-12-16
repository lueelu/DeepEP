// CPU executing selected production dispatch function bodies. Synchronous DMA
// copies and scalar vector-operation equivalents, NOT an Ascend timing emulator.
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#ifdef DEEPEP_EP16_PACKED_TILE4
#include <deep_ep/impls/ep/packed_tile4.hpp>
constexpr bool kPacked = true;
#else
constexpr bool kPacked = false;
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>
#include <sys/mman.h>
using namespace deep_ep;
#ifndef GROUP4_CAPTURE_CAPACITY
#define GROUP4_CAPTURE_CAPACITY 512
#endif
using L0 = layout::DispatchLayout<3584, GROUP4_CAPTURE_CAPACITY, 384, 8, layout::InputMode::Fp8>;
static constexpr unsigned W = 16, E = 384, K = 8;
static constexpr auto& mem = L0::kBanks[0];
static std::array<uint64_t, W> bases{};
static unsigned sender, worker, origin;
static int count_parent[W][W], mirror_parent[W][512];
static unsigned deliveries[W][W][512];

struct Event {
    unsigned src, dst, owner, core, rows, bytes, kind;
    int parent;
};
static std::vector<Event> events;
using event_t = unsigned;
enum { PIPE_V, PIPE_S, PIPE_MTE3, PIPE_MTE2, EVENT_ID0 = 0 };
enum class asc_load_l2_cache_mode { NORMAL_FIRST_VICTIM };
enum class asc_store_l2_cache_mode { NORMAL_FIRST_VICTIM };
using bfloat16_t = uint16_t;
inline void asc_sync_notify(unsigned, unsigned, unsigned) {}
inline void asc_sync_wait(unsigned, unsigned, unsigned) {}
inline void asc_copy_gm2ub_align(uint8_t* dst, const uint8_t* src, unsigned rows, unsigned bytes, unsigned,
                                 unsigned pad, bool padding, asc_load_l2_cache_mode, unsigned ss, unsigned ds)
{
    for (unsigned i = 0; i < rows; i++) {
        std::memcpy(dst + i * ds, src + i * ss, bytes);
        if (padding) std::memset(dst + i * ds + bytes, 0, pad);
    }
}
inline void asc_copy_ub2gm_align(uint8_t* dst, const uint8_t* src, unsigned rows, unsigned bytes,
                                 asc_store_l2_cache_mode, unsigned ds, unsigned ss)
{
    unsigned d = 0;
    const auto addr = reinterpret_cast<uintptr_t>(dst);
    while (d < W && !(addr >= bases[d] && addr < bases[d] + mem.end)) ++d;
    assert(d < W && addr + (rows - 1) * ds + bytes <= bases[d] + mem.end);
    unsigned off = unsigned(addr - bases[d]), kind = 0;
    int parent = -1;
    if (off >= mem.count_recv) {
        assert(rows == 1 && bytes == 512);
        if (off >= mem.count_relay) {
            kind = 4;
            unsigned target = L0::Wire::get_two_hop_target_rank(sender, (off - mem.count_relay) / 512);
            assert(d == (origin ^ 2U));
            count_parent[origin][target] = int(events.size());
        } else {
            kind = 3;
            unsigned source = (off - mem.count_recv) / 512;
            if (sender != source) {
                parent = count_parent[source][d];
                assert(parent >= 0);
            }
        }
    } else if (off >= mem.mirror) {
        kind = 1;
        unsigned t = (off - mem.mirror) / L0::kTokenGmStride;
        assert(d == (origin ^ 2U) && sender == origin && t + rows <= L0::kCapacity);
        for (unsigned i = 0; i < rows; i++) mirror_parent[origin][t + i] = int(events.size());
    } else {
        assert(off >= mem.recv);
        const unsigned within = (off - mem.recv) % L0::kTokenGmStride;
        assert(within == 0);
        unsigned slot = (off - mem.recv) / L0::kTokenGmStride, t = slot % L0::kCapacity;
        assert(slot / L0::kCapacity == origin && t + rows <= L0::kCapacity);
        for (unsigned i = 0; i < rows; i++) {
            assert(++deliveries[d][origin][t + i] == 1);
        }
        if (sender != origin) {
            kind = 2;
            parent = mirror_parent[origin][t];
            assert(parent >= 0);
            for (unsigned i = 1; i < rows; i++) assert(mirror_parent[origin][t + i] == parent);
        }
    }
    events.push_back({sender, d, origin, worker, rows, rows * bytes, kind, parent});
    for (unsigned i = 0; i < rows; i++) std::memcpy(dst + i * ds, src + i * ss, bytes);
}
namespace deep_ep {
template <class L>
struct WorkspaceCleanup {
    bool step()
    {
        return false;
    }
};
inline void ep16_fill_words_vf(uint32_t* p, unsigned v, unsigned n)
{
    std::fill_n(p, n, v);
}
template <class L>
void ep16_read_routes(uint64_t addr, uint32_t* p, unsigned bs)
{
    if (bs) std::memcpy(p, reinterpret_cast<void*>(addr), bs * L::kWeightBytes);
}
inline void ep16_count_expert_hits_vf(uint32_t* r, unsigned n, unsigned e, unsigned en, uint32_t* seen)
{
    std::fill_n(seen, en, 0U);
    for (unsigned i = 0; i < n; i++)
        if (r[i] >= e && r[i] < e + en) ++seen[r[i] - e];
}
template <class L>
void ep16_prepare_count_frame_vf(uint32_t* r, unsigned b, unsigned target, layout::CountFrame* f)
{
    std::memset(f, 0, sizeof(*f));
    f->num_tokens = b;
    for (unsigned t = 0; t < b; t++) {
        bool hit = false;
        for (unsigned j = 0; j < L::kTopK; j++) {
            unsigned e = r[t * L::kTopK + j];
            if (e < L::kNumExperts && e / L::kExpertsPerRank == target) {
                ++f->counts[e % L::kExpertsPerRank];
                hit = true;
            }
        }
        if (hit) {
            ++f->card_tokens;
            f->card_bitmap[t / 32] |= 1U << (t % 32);
        }
    }
    f->counts[0] |= b << kEp16CountTokenShift;
}
template <class L>
bool ep16_try_count_flags(layout::CountFrame* f, unsigned, typename L::CountPollUB*)
{
    assert(f->counts[0] != kEp16TokenSentinel);
    return true;
}
template <class L, class... Args>
void Ep16PublishPairPlans(Args...)
{
}  // Excluded from timing.
template <class L, class... Args>
void ep16_prefetch_bf16(Args...);
template <class... Args>
void ep16_compute_products_vf(Args...);
template <class... Args>
void ep16_quantize_products_vf(Args...);
inline void ep16_count_unready_probes_vf(uint32_t* out, uint32_t* p, unsigned rows, unsigned blocks, unsigned stride,
                                         uint16_t shift, uint32_t active)
{
    for (unsigned r = 0; r < rows; r++)
        if (active & (1U << r)) {
            out[r * 8] = 0;
            for (unsigned b = 0; b < blocks; b++) assert(p[r * stride + (b << shift)] != kEp16TokenSentinel);
        }
}
#include "actual_sender.inc"
}  // namespace deep_ep
int main(int argc, char**)
{
    // stdin: all 16 source lengths, then flat route IDs per source. -1 is masked.
    std::array<unsigned, W> bs{};
    for (auto& b : bs)
        if (!(std::cin >> b) || b > L0::kCapacity) return 2;
    std::array<std::vector<uint32_t>, W> routes;
    std::array<std::vector<uint8_t>, W> x, scales;
    std::memset(count_parent, -1, sizeof(count_parent));
    std::memset(mirror_parent, -1, sizeof(mirror_parent));
    for (unsigned s = 0; s < W; s++) {
        auto ptr = mmap(nullptr, mem.end, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        assert(ptr != MAP_FAILED);
        bases[s] = reinterpret_cast<uintptr_t>(ptr);
        routes[s].resize(bs[s] * K);
        for (auto& e : routes[s]) {
            int v;
            if (!(std::cin >> v) || v < -1 || v >= int(E)) return 3;
            e = uint32_t(v);
        }
        x[s].resize(bs[s] * L0::kHiddenBytes);
        scales[s].resize(bs[s] * L0::kScaleBytes);
        for (unsigned i = 0; i < x[s].size(); ++i) x[s][i] = (i * 11U + i / L0::kHiddenBytes * 13U + s * 17U) % 113;
        for (unsigned i = 0; i < scales[s].size(); ++i)
            scales[s][i] = (i * 7U + i / L0::kScaleBytes * 9U + s * 3U) % 109;
        for (unsigned t = 0; t < W; t++) mem.get_count_recv_ptr((uint8_t*)bases[s], t)->counts[0] = kEp16TokenSentinel;
        for (unsigned j = 0; j < 6; j++) mem.get_count_relay_ptr((uint8_t*)bases[s], j)->counts[0] = kEp16TokenSentinel;
    }
    WorkspaceCleanup<L0> clean;
    auto ub = std::make_unique<L0::SenderUB>();
    auto recv = std::make_unique<L0::ReceiverUBLayout>();
    constexpr unsigned cores = kSenderCount;
    for (sender = 0; sender < W; sender++) {
        origin = sender;
        for (worker = 12; worker < 28; worker++)
            ep16_publish_counts<L0>((uint8_t*)routes[sender].data(), nullptr, nullptr, bases.data(), sender, worker,
                                    mem, bs[sender], recv.get(), clean);
    }
    if (!kPacked)
        for (sender = 0; sender < W; sender++) {
            origin = sender ^ 2;
            for (worker = 28; worker < 34; worker++)
                ep16_forward_counts<L0>(bases.data(), bases[sender], sender, worker, mem, recv.get(), clean);
        }
    for (sender = 0; sender < W; sender++) {
        origin = sender;
        for (worker = 0; worker < cores; worker++)
            ep16_send_packets<L0>(x[sender].data(), (uint8_t*)routes[sender].data(), scales[sender].data(),
                                  bases.data(), sender, worker, mem, bs[sender], ub.get(), clean);
    }
    if (!kPacked)
        for (sender = 0; sender < W; sender++) {
            origin = sender ^ 2;
            for (worker = 0; worker < 12; worker++) {
                unsigned n = bs[origin] / 12, extra = bs[origin] % 12;
                ep16_relay_packet_tiles<L0>(bases.data(), sender, mem, worker * n + std::min(worker, extra),
                                            n + (worker < extra), ub.get(), clean);
            }
        }
    unsigned checked = 0;
    for (unsigned s = 0; s < W; s++) {
        std::array<unsigned, E> expert_count{};
        std::array<unsigned, W> cards{};
        for (unsigned t = 0; t < bs[s]; t++) {
            unsigned mask = 0, dups = 0;
            std::array<unsigned, K> q{};
            q.fill(65535);
            for (unsigned j = 0; j < K; j++) {
                unsigned e = routes[s][t * K + j];
                if (e >= E) continue;
                q[j] = expert_count[e]++;
                unsigned bit = 1U << (e / 24);
                dups |= mask & bit;
                mask |= bit;
                ++checked;
            }
            for (unsigned d = 0; d < W; d++) {
                bool hit = bool(mask & (1U << d));
                assert(deliveries[d][s][t] == unsigned(hit));
                auto frame = mem.get_count_recv_ptr((uint8_t*)bases[d], s);
                assert(((frame->card_bitmap[t / 32] >> (t % 32)) & 1U) == unsigned(hit));
                if (!hit) continue;
                ++cards[d];
                auto packet = mem.get_recv_buffer((uint8_t*)bases[d]).get_token_buffer(s, t);
                alignas(32) uint8_t snapshot[L0::kTokenUbStride];
#ifdef DEEPEP_EP16_PACKED_TILE4
                {
                    std::memcpy(snapshot, packet.get_base_ptr<uint8_t>(), sizeof(snapshot));
                    packet = layout::TokenLayout<>(L0::kHiddenElems, L0::kInputMode, snapshot);
                    packed_tile4::decode(reinterpret_cast<uint16_t*>(snapshot + packed_tile4::kCodeOffset),
                                         packet.get_expert_ids_ptr<uint16_t>(),
                                         packet.get_expert_ordinals_ptr<uint16_t>(),
                                         packet.get_global_id_ptr<uint32_t>(), s * L0::kCapacity + t);
                }
#endif
                assert(!memcmp(packet.get_hidden_ptr<uint8_t>(), x[s].data() + t * L0::kHiddenBytes, L0::kHiddenBytes));
                assert(!memcmp(packet.get_sf_ptr<uint8_t>(), scales[s].data() + t * L0::kScaleBytes, L0::kScaleBytes));
                auto head = packet.get_global_id_ptr<uint32_t>();
                assert(head[0] == s * L0::kCapacity + t && head[1] == dups);
                for (unsigned j = 0; j < K; j++) {
                    unsigned e = routes[s][t * K + j];
                    assert(packet.get_expert_ids_ptr<uint16_t>()[j] == (e < E ? e : 65535));
                    assert(packet.get_expert_ordinals_ptr<uint16_t>()[j] == q[j]);
                }
            }
        }
        for (unsigned d = 0; d < W; d++) {
            auto f = mem.get_count_recv_ptr((uint8_t*)bases[d], s);
            assert(f->num_tokens == bs[s] && f->card_tokens == cards[d]);
            for (unsigned j = 0; j < 24; j++) assert((f->counts[j] & 0xffffU) == expert_count[d * 24 + j]);
        }
    }
    if (argc > 1) {
        std::cout << "src,dst,origin,core,rows,bytes,kind,parent\n";
        for (auto e : events)
            std::cout << e.src << ',' << e.dst << ',' << e.owner << ',' << e.core << ',' << e.rows << ',' << e.bytes
                      << ',' << e.kind << ',' << e.parent << '\n';
    } else
        std::cout << "PASS " << checked << " expert entries; " << events.size() << " writes; " << L0::kTokenWireBytes
                  << " B/row\n";
    for (auto addr : bases) munmap((void*)addr, mem.end);
}
