#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ascend_deepep::runtime {

// Cancellation is sticky for this runtime. It never clears publication slots or
// frees memory: the device may still be writing after the host wait returns.
class NotifyHostWait {
public:
    enum class Stage { Pending, FirstReady, AllReady };

    void Abort() noexcept
    {
        aborted_.store(true, std::memory_order_release);
    }

    void Check() const
    {
        if (aborted_.load(std::memory_order_acquire)) {
            throw std::runtime_error(
                "[DEEPEP_NOTIFY_WAIT_ABORTED] Notify host-count wait cancelled; "
                "quiesce device work and reinitialize the Buffer before reuse");
        }
    }

    std::vector<int32_t> Wait(const uint32_t* slots, std::size_t count, uint32_t timeout_seconds, int rank,
                              uint32_t instance_id, int64_t* total_observed_ns = nullptr) const
    {
        return Wait(slots, count, timeout_seconds, rank, instance_id, total_observed_ns, [](Stage) {});
    }

    template <typename Observe>
    std::vector<int32_t> Wait(const uint32_t* slots, std::size_t count, uint32_t timeout_seconds, int rank,
                              uint32_t instance_id, int64_t* total_observed_ns, Observe observe) const
    {
        Check();
        const auto start = std::chrono::steady_clock::now();
        const auto timeout = std::chrono::seconds(timeout_seconds);
        std::vector<int32_t> counts(count);
        for (std::size_t i = 0; i < count; ++i) {
            Check();
            auto value = __atomic_load_n(slots + i, __ATOMIC_ACQUIRE);
            if (value == 0) observe(Stage::Pending);
            while (value == 0) {
                Check();
                const auto elapsed = std::chrono::steady_clock::now() - start;
                if (elapsed >= timeout) {
                    // Cancellation observed at the deadline is not a timeout.
                    Check();
                    const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
                    std::fprintf(stderr,
                                 "[DEEPEP_CPU_TIMEOUT] op=notify_dispatch stage=host_counts rank=%d instance_id=%u "
                                 "count_slot=%zu count_slots=%zu observed=%u elapsed_us=%lld timeout_s=%u\n",
                                 rank, instance_id, i, count, value, static_cast<long long>(elapsed_us),
                                 timeout_seconds);
                    std::fflush(stderr);
                    throw std::runtime_error("timed out waiting for Notify host counts on rank " +
                                             std::to_string(rank) + " at slot " + std::to_string(i) + " after " +
                                             std::to_string(timeout_seconds) + " seconds");
                }
                value = __atomic_load_n(slots + i, __ATOMIC_ACQUIRE);
            }
            if (value - 1U > uint32_t(std::numeric_limits<int32_t>::max()))
                throw std::runtime_error("invalid Notify host count");
            counts[i] = static_cast<int32_t>(value - 1U);
            if (i == 0 && total_observed_ns != nullptr) {
                *total_observed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch())
                                         .count();
            }
            if (i == 0) observe(Stage::FirstReady);
        }
        Check();
        observe(Stage::AllReady);
        return counts;
    }

private:
    std::atomic<bool> aborted_{false};
};

}  // namespace ascend_deepep::runtime
