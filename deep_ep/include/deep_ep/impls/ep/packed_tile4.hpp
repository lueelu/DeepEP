#pragma once
#include <deep_ep/common/compiled.hpp>

namespace deep_ep::packed_tile4 {
constexpr uint32_t kTile = 4;
constexpr uint32_t kCodeOffset = 3584 + 112;  // 16 unused bytes after the FP32 scale groups
constexpr uint32_t kShortBytes = kCodeOffset + 16;
constexpr uint16_t kEscape = 0xfffe, kInvalid = 0xffff;

// Valid experts are <384, so neither reserved code is representable.
template <class Packed, class Ids, class Ordinals>
__aicore__ inline bool encode(Packed codes, Ids ids, Ordinals ordinals)
{
    bool full = false;
    for (uint32_t k = 0; k < 8; ++k) {
        const bool valid = ids[k] < 384;
        full |= valid && ordinals[k] >= 128;
        codes[k] = valid ? uint16_t(ids[k] | (ordinals[k] << 9U)) : kInvalid;
    }
    if (full) codes[0] = kEscape;
    return full;
}

template <class Packed, class Ids, class Ordinals, class Header>
__aicore__ inline void decode(Packed codes, Ids ids, Ordinals ordinals, Header header, uint32_t global_slot)
{
    if (codes[0] == kEscape) return;  // The stock trailer is present and untouched.
    uint32_t cards = 0, duplicates = 0;
    for (uint32_t k = 0; k < 8; ++k) {
        const uint16_t code = codes[k];
        ids[k] = code == kInvalid ? kInvalid : uint16_t(code & 511U);
        ordinals[k] = code == kInvalid ? kInvalid : uint16_t(code >> 9U);
        if (code != kInvalid) {
            const uint32_t bit = 1U << (uint32_t(ids[k]) / 24U);
            duplicates |= cards & bit;
            cards |= bit;
        }
    }
    header[0] = global_slot;
    header[1] = duplicates;
    header[2] = 0;
}
}  // namespace deep_ep::packed_tile4
