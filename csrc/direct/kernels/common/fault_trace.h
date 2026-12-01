#pragma once
#include "../../../runtime/fault_trace_abi.h"
#include "kernel_operator.h"
#include "shmem.h"

namespace deepep::fault {
constexpr uint64_t FileId(const char* text) {
    uint64_t hash = 14695981039346656037ULL;
    while (*text) { hash ^= static_cast<unsigned char>(*text++); hash *= 1099511628211ULL; }
    return hash;
}
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
class DeviceTrace {
public:
    __aicore__ explicit DeviceTrace(Config config) : config_(config) {}
    __aicore__ bool Enabled() const { return config_.address != 0; }
    __aicore__ void Record(uint64_t file, uint64_t line, Kind kind,
        uint64_t src = 0, uint64_t dst = 0, uint64_t bytes = 0, uint64_t blocks = 0,
        uint64_t src_stride = 0, uint64_t dst_stride = 0, uint64_t spaces = 0,
        uint64_t peer = UINT32_MAX, uint64_t qp = UINT32_MAX, uint64_t state = 0,
        uint64_t expected = 0, uint64_t observed = 0, uint64_t format = 0, uint64_t element = 0) const
    {
        if (!Enabled()) return;
        const uint32_t core = get_block_idx() * get_subblockdim() + get_subblockid();
        if (core >= config_.cores) return;
        auto* header = reinterpret_cast<__gm__ volatile uint64_t*>(config_.address) +
            uint64_t(core) * (kHeaderWords + uint64_t(config_.capacity) * kWords);
        header[0] = kMagic;
        header[1] = config_.call;
        header[4] = config_.capacity;
        header[5] = core;
        const uint64_t index = header[2];
        if (index >= config_.capacity) {
            header[3] = header[3] + 1;
            dcci_cacheline(reinterpret_cast<__gm__ uint8_t*>(config_.address) +
                uint64_t(core) * (kHeaderWords + uint64_t(config_.capacity) * kWords) * 8);
            return;
        }
        auto* record = header + kHeaderWords + index * kWords;
        record[0] = 0;
        record[1] = config_.call;
        record[2] = file;
        record[3] = line;
        record[4] = kind;
        record[5] = uint64_t(AscendC::GetSystemCycle());
        record[6] = src; record[7] = dst; record[8] = bytes; record[9] = blocks;
        record[10] = src_stride; record[11] = dst_stride; record[12] = spaces;
        record[13] = peer; record[14] = qp; record[15] = state;
        record[16] = expected; record[17] = observed; record[18] = format;
        record[19] = element; record[20] = core;
        // Scalar publication only. This does not drain MTE/VF/UDMA producers.
        for (uint32_t offset = 0; offset < kWords * 8; offset += 64)
            dcci_cacheline(reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ uint64_t*>(record)) + offset);
        record[0] = index + 1;
        dcci_cacheline(reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ uint64_t*>(record)));
        header[2] = index + 1;
        dcci_cacheline(reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ uint64_t*>(header)));
    }
    template <typename T>
    __aicore__ static uint64_t Address(const AscendC::GlobalTensor<T>& tensor) {
        return reinterpret_cast<uint64_t>(tensor.GetPhyAddr());
    }
    template <typename T>
    __aicore__ static uint64_t Address(const AscendC::LocalTensor<T>& tensor) {
        return reinterpret_cast<uint64_t>(tensor.GetPhyAddr());
    }
    template <typename T>
    __aicore__ static uint64_t Memory(const AscendC::GlobalTensor<T>&) { return GM; }
    template <typename T>
    __aicore__ static uint64_t Memory(const AscendC::LocalTensor<T>&) { return UB; }
    template <typename T>
    __aicore__ static uint64_t ElementBytes(const AscendC::GlobalTensor<T>&) { return sizeof(T); }
    template <typename T>
    __aicore__ static uint64_t ElementBytes(const AscendC::LocalTensor<T>&) { return sizeof(T); }
    template <typename D, typename S>
    __aicore__ void CopyInfo(uint64_t file, uint64_t line, const D& dst, const S& src,
                             const AscendC::DataCopyExtParams& params) const {
        if (!Enabled()) return;
        Record(file, line, CopyIssue, Address(src), Address(dst), params.blockLen, params.blockCount,
               params.srcStride, params.dstStride, Memory(src) | (Memory(dst) << 8),
               UINT32_MAX, UINT32_MAX, 0, 0, 0, 1, ElementBytes(src));
    }
    template <typename D, typename S>
    __aicore__ void CopyInfo(uint64_t file, uint64_t line, const D& dst, const S& src,
                             const AscendC::DataCopyParams& params) const {
        if (!Enabled()) return;
        Record(file, line, CopyIssue, Address(src), Address(dst), params.blockLen, params.blockCount,
               params.srcStride, params.dstStride, Memory(src) | (Memory(dst) << 8),
               UINT32_MAX, UINT32_MAX, 0, 0, 0, 2, ElementBytes(src));
    }
    template <typename D, typename S>
    __aicore__ void CopyInfo(uint64_t file, uint64_t line, const D& dst, const S& src, uint32_t count) const {
        if (!Enabled()) return;
        Record(file, line, CopyIssue, Address(src), Address(dst), count, 1, 0, 0,
               Memory(src) | (Memory(dst) << 8), UINT32_MAX, UINT32_MAX, 0, 0, 0, 3, ElementBytes(src));
    }
    template <typename D, typename S, typename P, typename... Args>
    __aicore__ void CopyPad(uint64_t file, uint64_t line, const D& dst, const S& src, P params, Args... args) const {
        CopyInfo(file, line, dst, src, params);
        AscendC::DataCopyPad(dst, src, params, args...);
        Record(file, line, CopyReturned);
    }
    template <typename D, typename S, typename P>
    __aicore__ void Copy(uint64_t file, uint64_t line, const D& dst, const S& src, P params) const {
        CopyInfo(file, line, dst, src, params);
        AscendC::DataCopy(dst, src, params);
        Record(file, line, CopyReturned);
    }
    template <typename T>
    __aicore__ T Read(uint64_t file, uint64_t line, const AscendC::GlobalTensor<T>& tensor, uint64_t index) const {
        Record(file, line, ScalarRead, Enabled() ? Address(tensor) + index * sizeof(T) : 0,
               0, sizeof(T), 1, 0, 0, GM);
        return tensor.GetValue(index);
    }
    template <typename T>
    __aicore__ T Read(uint64_t, uint64_t, const AscendC::LocalTensor<T>& tensor, uint64_t index) const {
        return tensor.GetValue(index);
    }
private:
    Config config_;
};
#endif
}
#define DEEPEP_FAULT_SITE ::deepep::fault::FileId(__FILE__), __LINE__
