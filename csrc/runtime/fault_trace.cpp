#include "fault_trace.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>

namespace {
struct Slot {
    deepep::fault::Config config{};
    void* host = nullptr;
    aclrtEvent event = nullptr;
    std::thread::id owner;
    bool pending = false;
    bool failed = false;
};
struct Pool { std::array<Slot, 4> slots; };
std::mutex mutex;
// Deliberately avoid ACL calls from static destructors after runtime shutdown.
auto& Pools() {
    static auto* pools = new std::map<std::pair<int32_t, uint32_t>, Pool>;
    return *pools;
}
std::atomic<uint64_t> sequence{0};
uint64_t Micros() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
const char* Directory() {
    // Freeze configuration before the first Buffer; in-flight captures retain
    // the same destination even if an application later edits its environment.
    static const std::string directory = [] {
        const char* value = std::getenv("DEEPEP_FAULT_TRACE_DIR");
        return std::string(value ? value : "");
    }();
    return directory.c_str();
}
std::string Prefix() {
    char hostname[256]{};
    gethostname(hostname, sizeof(hostname) - 1);
    return std::string(Directory()) + "/" + hostname + "-" + std::to_string(getpid());
}
FILE* Log() {
    const char* dir = Directory();
    if (!dir || !*dir) return nullptr;
    std::filesystem::create_directories(dir);
    auto* file = std::fopen((Prefix() + ".jsonl").c_str(), "a");
    if (!file) throw std::runtime_error("Cannot open DEEPEP_FAULT_TRACE_DIR log");
    return file;
}
void Check(aclError code, const char* operation) {
    if (code != ACL_SUCCESS)
        throw std::runtime_error(std::string("fault trace ") + operation + " failed: " + std::to_string(code));
}
uint32_t Capacity() {
    const char* value = std::getenv("DEEPEP_FAULT_TRACE_RECORDS");
    if (!value) return 4096;
    char* end = nullptr;
    const unsigned long count = std::strtoul(value, &end, 10);
    if (!*value || *end || count < 64 || count > 65536)
        throw std::runtime_error("DEEPEP_FAULT_TRACE_RECORDS must be in [64,65536]");
    return static_cast<uint32_t>(count);
}
void Save(const Slot& slot, int device, uint32_t instance, size_t index) {
    // Keep four most recently completed captures per instance. A failed launch
    // remains in device GM for exception dump and is never copied here.
    const auto path = Prefix() + "-d" + std::to_string(device) + "-i" + std::to_string(instance) +
                      "-s" + std::to_string(index) + ".bin";
    auto* file = std::fopen(path.c_str(), "wb");
    if (!file) throw std::runtime_error("Cannot save fault trace capture");
    const auto bytes = deepep::fault::Bytes(slot.config.cores, slot.config.capacity);
    const size_t written = std::fwrite(slot.host, 1, bytes, file);
    const int closed = std::fclose(file);
    if (written != bytes || closed != 0) throw std::runtime_error("Incomplete fault trace capture");
}
}

extern "C" deepep::fault::Config deepep_fault_begin(
    uint32_t instance, int rank, uint32_t cores, void* stream, const char* operation)
{
    if (!Directory() || !*Directory()) return {};
    if (!cores || cores > 128) throw std::runtime_error("fault trace supports 1..128 AIVs");
    std::lock_guard<std::mutex> lock(mutex);
    int32_t device;
    Check(aclrtGetDevice(&device), "get device");
    const uint64_t call = ++sequence;
    auto& pool = Pools()[{device, instance}];
    const uint32_t capacity = Capacity();
    for (size_t offset = 0; offset < pool.slots.size(); ++offset) {
        const size_t i = (call - 1 + offset) % pool.slots.size();
        auto& slot = pool.slots[i];
        if (slot.failed) continue;
        if (slot.pending) {
            // Keep record/query on the same Host thread (ACL event contract).
            if (slot.owner != std::this_thread::get_id()) continue;
            aclrtEventRecordedStatus status;
            const auto result = aclrtQueryEventStatus(slot.event, &status);
            if (result != ACL_SUCCESS) { slot.failed = true; continue; }
            if (status != ACL_EVENT_RECORDED_STATUS_COMPLETE) continue;
            Save(slot, device, instance, i);
            Check(aclrtDestroyEvent(slot.event), "retire completed event");
            slot.event = nullptr;
            slot.pending = false;
        }
        const uint64_t bytes = deepep::fault::Bytes(cores, capacity);
        if (slot.config.address && (slot.config.cores != cores || slot.config.capacity != capacity)) {
            Check(aclrtFree(reinterpret_cast<void*>(slot.config.address)), "free completed trace");
            slot.config.address = 0;
            Check(aclrtFreeHost(slot.host), "free completed snapshot");
            slot.host = nullptr;
        }
        if (!slot.config.address) {
            void* address = nullptr;
            Check(aclrtMalloc(&address, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate device trace");
            slot.config = {reinterpret_cast<uint64_t>(address), call, capacity, cores};
            try {
                Check(aclrtMallocHost(&slot.host, bytes), "allocate snapshot");
            } catch (...) { slot.failed = true; throw; }
        }
        if (!slot.event) Check(aclrtCreateEvent(&slot.event), "create completion event");
        slot.config.call = call;
        slot.owner = std::this_thread::get_id();
        // Reserve before queuing anything. Exceptions pin the allocation.
        slot.failed = true;
        Check(aclrtMemsetAsync(reinterpret_cast<void*>(slot.config.address), bytes, 0, bytes, stream), "clear trace");
        auto* file = Log();
        std::fprintf(file, "{\"event\":\"launch\",\"time_us\":%llu,\"call\":%llu,\"device\":%d,"
            "\"rank\":%d,\"instance\":%u,\"operation\":\"%s\",\"stream\":%llu,\"trace\":%llu,"
            "\"bytes\":%llu,\"cores\":%u,\"capacity\":%u,\"slot\":%zu}\n",
            (unsigned long long)Micros(), (unsigned long long)call, device, rank, instance, operation,
            (unsigned long long)reinterpret_cast<uint64_t>(stream), (unsigned long long)slot.config.address,
            (unsigned long long)bytes, cores, capacity, i);
        std::fclose(file);
        return slot.config;
    }
    auto* file = Log();
    std::fprintf(file, "{\"event\":\"trace_unavailable\",\"call\":%llu,\"device\":%d,\"instance\":%u,"
        "\"reason\":\"all_slots_in_flight_or_failed\"}\n", (unsigned long long)call, device, instance);
    std::fclose(file);
    return {};
}

extern "C" void deepep_fault_end(deepep::fault::Config config, void* stream, bool failed)
{
    if (!config.address) return;
    // Never throw from the scope destructor, and never enqueue recovery reads
    // after a Host exception. The original error must remain visible.
    try {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& entry : Pools()) for (auto& slot : entry.second.slots) {
            if (slot.config.address != config.address || slot.config.call != config.call) continue;
            if (failed) return;
            const uint64_t bytes = deepep::fault::Bytes(config.cores, config.capacity);
            Check(aclrtMemcpyAsync(slot.host, bytes, reinterpret_cast<void*>(config.address), bytes,
                                  ACL_MEMCPY_DEVICE_TO_HOST, stream), "snapshot");
            Check(aclrtRecordEvent(slot.event, stream), "record completion");
            slot.pending = true;
            slot.failed = false;
            return;
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[DEEPEP_FAULT_TRACE_ERROR] call=%llu %s\n",
                     (unsigned long long)config.call, error.what());
    }
}

extern "C" void deepep_fault_region(deepep::fault::Config config, const char* name, const void* address, uint64_t bytes)
{
    if (!config.address) return;
    std::lock_guard<std::mutex> lock(mutex);
    auto* file = Log();
    std::fprintf(file, "{\"event\":\"region\",\"call\":%llu,\"name\":\"%s\",\"address\":%llu,\"bytes\":%llu}\n",
        (unsigned long long)config.call, name, (unsigned long long)reinterpret_cast<uint64_t>(address),
        (unsigned long long)bytes);
    std::fclose(file);
}

extern "C" void deepep_fault_lifecycle(uint32_t instance, int rank, const char* phase, const void* address, uint64_t bytes)
{
    if (!Directory() || !*Directory()) return;
    std::lock_guard<std::mutex> lock(mutex);
    int32_t device = -1;
    (void)aclrtGetDevice(&device);
    auto* file = Log();
    std::fprintf(file, "{\"event\":\"%s\",\"time_us\":%llu,\"rank\":%d,\"device\":%d,\"instance\":%u,"
        "\"address\":%llu,\"bytes\":%llu}\n", phase, (unsigned long long)Micros(), rank, device, instance,
        (unsigned long long)reinterpret_cast<uint64_t>(address), (unsigned long long)bytes);
    std::fclose(file);
}

extern "C" void deepep_fault_release(uint32_t instance)
{
    if (!Directory() || !*Directory()) return;
    std::lock_guard<std::mutex> lock(mutex);
    int32_t device;
    Check(aclrtGetDevice(&device), "get device for release");
    auto found = Pools().find({device, instance});
    if (found == Pools().end()) return;
    // Only called after a successful device-wide synchronization. Failed slots
    // are preserved until process teardown for post-mortem capture.
    for (size_t i = 0; i < found->second.slots.size(); ++i) {
        auto& slot = found->second.slots[i];
        if (slot.failed) continue;
        if (slot.pending) { Save(slot, device, instance, i); slot.pending = false; }
        if (slot.config.address) Check(aclrtFree(reinterpret_cast<void*>(slot.config.address)), "release trace");
        if (slot.host) Check(aclrtFreeHost(slot.host), "release snapshot");
        if (slot.event) Check(aclrtDestroyEvent(slot.event), "release event");
        slot = {};
    }
}

extern "C" void deepep_fault_tiling(deepep::fault::Config config, const void* data, uint64_t bytes)
{
    if (!config.address) return;
    std::lock_guard<std::mutex> lock(mutex);
    auto* file = Log();
    std::fprintf(file, "{\"event\":\"tiling\",\"call\":%llu,\"hex\":\"", (unsigned long long)config.call);
    const auto* values = static_cast<const unsigned char*>(data);
    for (uint64_t i = 0; i < bytes; ++i) std::fprintf(file, "%02x", values[i]);
    std::fprintf(file, "\"}\n");
    std::fclose(file);
}

extern "C" void deepep_fault_shape(deepep::fault::Config config, uint32_t world, uint32_t tokens,
                                  uint32_t hidden, uint32_t topk, uint32_t channels)
{
    if (!config.address) return;
    std::lock_guard<std::mutex> lock(mutex);
    auto* file = Log();
    std::fprintf(file, "{\"event\":\"shape\",\"call\":%llu,\"world\":%u,\"tokens\":%u,"
        "\"hidden\":%u,\"topk\":%u,\"channels\":%u}\n",
        (unsigned long long)config.call, world, tokens, hidden, topk, channels);
    std::fclose(file);
}
