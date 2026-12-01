#pragma once
#include "fault_trace_abi.h"
#include <acl/acl.h>
#include <exception>

extern "C" {
deepep::fault::Config deepep_fault_begin(uint32_t instance, int rank, uint32_t cores,
                                       void* stream, const char* operation);
void deepep_fault_end(deepep::fault::Config config, void* stream, bool failed);
void deepep_fault_region(deepep::fault::Config config, const char* name, const void* address, uint64_t bytes);
void deepep_fault_lifecycle(uint32_t instance, int rank, const char* phase, const void* address, uint64_t bytes);
void deepep_fault_shape(deepep::fault::Config config, uint32_t world, uint32_t tokens, uint32_t hidden, uint32_t topk, uint32_t channels);
void deepep_fault_tiling(deepep::fault::Config config, const void* data, uint64_t bytes);
void deepep_fault_release(uint32_t instance);
}
namespace deepep::fault {
class Launch {
public:
    Launch(uint32_t instance, int rank, uint32_t cores, void* stream, const char* operation)
        : config(deepep_fault_begin(instance, rank, cores, stream, operation)), stream_(stream),
          exceptions_(std::uncaught_exceptions()) {}
    ~Launch() { deepep_fault_end(config, stream_, std::uncaught_exceptions() > exceptions_); }
    Launch(const Launch&) = delete;
    Launch& operator=(const Launch&) = delete;
    void Region(const char* name, const void* address, uint64_t bytes) {
        if (config.address) deepep_fault_region(config, name, address, bytes);
    }
    Config config;
private:
    void* stream_;
    int exceptions_;
};
}
