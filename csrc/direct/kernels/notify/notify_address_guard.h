#pragma once
#include "kernel_operator.h"
#include "common/notify_address_checks.h"
#include "shmem.h"

namespace ascend_deepep::notify_check {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
class Guard {
public:
    __aicore__ Guard(const Config& config, uint64_t ub_base, uint64_t ub_bytes)
        : config_(config), ub_{ub_base, ub_bytes} {}
    __aicore__ bool Enabled() const { return config_.enabled != 0; }

    // CANN device string literals (including __FILE__) live in GM. Preserve
    // that address space through every forwarding helper, not a pointer cast.
    __aicore__ bool Fail(const __gm__ char* file, uint32_t line, const __gm__ char* reason, uint64_t address,
                        uint64_t bytes, Range allowed, uint32_t peer = UINT32_MAX) const {
        AscendC::printf("DEEPEP_NOTIFY_ADDRESS_ERROR rank=%u instance=%u call=%llu core=%u "
                       "site=%s:%u reason=%s peer=%u address=0x%llx bytes=%llu base=0x%llx capacity=%llu\n",
            config_.rank, config_.instance, static_cast<unsigned long long>(config_.call),
            get_block_idx() * get_subblockdim() + get_subblockid(), file, line, reason, peer,
            static_cast<unsigned long long>(address), static_cast<unsigned long long>(bytes),
            static_cast<unsigned long long>(allowed.base), static_cast<unsigned long long>(allowed.bytes));
        if (in_copy_)
            AscendC::printf("DEEPEP_NOTIFY_COPY src=0x%llx dst=0x%llx blockLen=%u blockCount=%u "
                           "srcStride=%u dstStride=%u mapping_peer=%u\n",
                static_cast<unsigned long long>(copy_src_), static_cast<unsigned long long>(copy_dst_),
                copy_.blockLen, static_cast<uint32_t>(copy_.blockCount),
                copy_.srcStride, copy_.dstStride, peer_);
        trap();
        return false;
    }

    // Validate both whole-allocation and interior translations before using the
    // returned peer pointer. This does not query hardware registration/health.
    __aicore__ __gm__ void* Remote(const __gm__ char* file, uint32_t line, __gm__ void* local, uint32_t peer) {
        if (!Enabled()) return aclshmem_ptr(local, peer);
        if (peer >= config_.world || reinterpret_cast<uint64_t>(local) != config_.regions[Workspace].base) {
            Fail(file, line, "remote_input", reinterpret_cast<uint64_t>(local), 0,
                 config_.regions[Workspace], peer);
            return nullptr;
        }
        auto* allocation = aclshmem_ptr(reinterpret_cast<__gm__ uint8_t*>(config_.allocation.base), peer);
        auto* translated = aclshmem_ptr(local, peer);
        uint64_t expected = 0;
        const uint64_t address = reinterpret_cast<uint64_t>(translated);
        if (!allocation || !translated || !Add(reinterpret_cast<uint64_t>(allocation), config_.notify_offset, expected) ||
            expected != address || address % 32 != 0 ||
            !Contains({reinterpret_cast<uint64_t>(allocation), config_.allocation.bytes},
                      address, config_.regions[Workspace].bytes)) {
            Fail(file, line, "remote_mapping", address, config_.regions[Workspace].bytes,
                 {reinterpret_cast<uint64_t>(allocation), config_.allocation.bytes}, peer);
            return nullptr;
        }
        remote_ = {address, config_.regions[Workspace].bytes};
        peer_ = peer;
        return translated;
    }

    template <typename T>
    __aicore__ bool Endpoint(const __gm__ char* file, uint32_t line, const AscendC::GlobalTensor<T>& tensor,
                            uint64_t bytes) const {
        if (!Enabled() || !bytes) return true;
        const uint64_t address = reinterpret_cast<uint64_t>(tensor.GetPhyAddr());
        if (address && remote_.bytes && Contains(remote_, address, bytes)) return true;
        for (uint32_t i = 0; i < RegionCount; ++i)
            if (address && config_.regions[i].base && Contains(config_.regions[i], address, bytes)) return true;
        Range nearest{};
        uint32_t peer = UINT32_MAX;
        // Include a known start's capacity even when the requested end exceeds it.
        for (uint32_t i = 0; i < RegionCount; ++i)
            if (config_.regions[i].bytes && Contains(config_.regions[i], address, 0)) nearest = config_.regions[i];
        if (remote_.bytes && Contains(remote_, address, 0)) { nearest = remote_; peer = peer_; }
        return Fail(file, line, "gm_range", address, bytes, nearest, peer);
    }
    template <typename T>
    __aicore__ bool Endpoint(const __gm__ char* file, uint32_t line, const AscendC::LocalTensor<T>& tensor,
                            uint64_t bytes) const {
        const uint64_t address = reinterpret_cast<uint64_t>(tensor.GetPhyAddr());
        return !Enabled() || !bytes || Contains(ub_, address, bytes) || Fail(file, line, "ub_range", address, bytes, ub_);
    }
    template <typename T> __aicore__ static bool IsUb(const AscendC::LocalTensor<T>&) { return true; }
    template <typename T> __aicore__ static bool IsUb(const AscendC::GlobalTensor<T>&) { return false; }

    template <typename D, typename S>
    __aicore__ bool CopyCheck(const __gm__ char* file, uint32_t line, const D& dst, const S& src,
                             const AscendC::DataCopyExtParams& params, uint64_t padding = 0) const {
        if (!Enabled()) return true;
        if (!params.blockCount || !params.blockLen)
            return Fail(file, line, "empty_copy", 0, params.blockLen, {});
        in_copy_ = true;
        copy_src_ = reinterpret_cast<uint64_t>(src.GetPhyAddr());
        copy_dst_ = reinterpret_cast<uint64_t>(dst.GetPhyAddr());
        copy_ = params;
        uint64_t source_bytes = 0, target_bytes = 0;
        if (!Extent(params.blockLen, params.blockCount, params.srcStride, IsUb(src), 0, source_bytes) ||
            !Extent(params.blockLen, params.blockCount, params.dstStride, IsUb(dst), padding, target_bytes))
            return Fail(file, line, "copy_extent_overflow", 0, params.blockLen, {});
        const bool valid = Endpoint(file, line, src, source_bytes) && Endpoint(file, line, dst, target_bytes);
        in_copy_ = false;
        return valid;
    }
    template <typename D, typename S>
    __aicore__ void CopyPad(const __gm__ char* file, uint32_t line, const D& dst, const S& src,
                           const AscendC::DataCopyExtParams& params) const {
        if (CopyCheck(file, line, dst, src, params)) AscendC::DataCopyPad(dst, src, params);
    }
    template <typename D, typename S, typename T>
    __aicore__ void CopyPad(const __gm__ char* file, uint32_t line, const D& dst, const S& src,
                           const AscendC::DataCopyExtParams& params, const AscendC::DataCopyPadExtParams<T>& pad) const {
        const uint64_t padding = (uint64_t(pad.leftPadding) + pad.rightPadding) * sizeof(T);
        if (CopyCheck(file, line, dst, src, params, padding)) AscendC::DataCopyPad(dst, src, params, pad);
    }
private:
    const Config& config_;
    Range ub_;
    Range remote_{};
    uint32_t peer_ = UINT32_MAX;
    mutable bool in_copy_ = false;
    mutable uint64_t copy_src_ = 0, copy_dst_ = 0;
    mutable AscendC::DataCopyExtParams copy_{};
};
#endif
} // namespace ascend_deepep::notify_check

#define DEEPEP_NOTIFY_SITE __FILE__, __LINE__
