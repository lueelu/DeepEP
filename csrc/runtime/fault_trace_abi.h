#pragma once
#include <cstdint>

namespace deepep::fault {
// Versioned binary ABI. Each AIV is the sole writer of its header and records.
// Records never wrap within a launch. An overflowing launch retains its first
// records and increments dropped, rather than overwriting outstanding requests.
constexpr uint64_t kMagic = 0x4450455046540001ULL;
constexpr uint32_t kWords = 24;
constexpr uint32_t kHeaderWords = 8;
struct Config {
    uint64_t address;
    uint64_t call;
    uint32_t capacity;
    uint32_t cores;
};
enum Kind : uint64_t {
    Enter = 1, CopyIssue, CopyReturned, DependencyEnter, DependencyReturned,
    CollectiveEnter, CollectiveReturned, Wqe, DoorbellEnter, DoorbellReturned,
    QuietEnter, QuietReturned, WaitEnter, WaitObserved, Exit, Mapping, ScalarRead, ScalarWrite
};
enum Space : uint64_t { Unknown = 0, GM = 1, UB = 2 };
// Raw copy blockLen/srcStride/dstStride are preserved with element size and
// parameter format (1=DataCopyExtParams bytes, 2=DataCopyParams blocks,
// 3=element-count overload). The decoder must not invent contiguous ranges.
inline constexpr uint64_t Bytes(uint32_t cores, uint32_t capacity) {
    return uint64_t(cores) * (kHeaderWords + uint64_t(capacity) * kWords) * sizeof(uint64_t);
}
} // namespace deepep::fault
