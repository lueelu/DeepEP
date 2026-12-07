// Group4Fast weighted BF16 partial return, independent of Direct experiments.
#pragma once
#include "combine_ep16.hpp"
namespace deep_ep {
static uint32_t combine_ep16_group4_fast_fm_cores() {
    const char* raw=std::getenv("DEEPEP_UBX_EP16_GROUP4_FAST_FM_CORES");
    const std::string value=raw?raw:"21";
    if(value!="20" && value!="21" && value!="22")
        throw std::invalid_argument("Group4Fast FM cores must be 20, 21 or 22");
    return uint32_t(std::stoul(value));
}
static inline uint32_t combine_ep16_group4_fast_plan_mask() {
    const char* raw=std::getenv("DEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK");
    const std::string value=raw?raw:"0";
    if(value!="0" && value!="1" && value!="2" && value!="3")
        throw std::invalid_argument("Group4Fast plan mask must be 0, 1, 2 or 3");
    return uint32_t(std::stoul(value));
}
static inline uint32_t combine_ep16_group4_fast_tight_probe() {
    const char* raw=std::getenv("DEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE");
    const std::string value=raw?raw:"0";
    if(value!="0" && value!="1")throw std::invalid_argument("Group4Fast tight probe must be 0 or 1");
    return uint32_t(std::stoul(value));
}
static inline uint32_t combine_ep16_group4_fast_output_slots() {
    const char* raw=std::getenv("DEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS");
    const std::string value=raw?raw:"2";
    if(value!="2" && value!="4" && value!="6")throw std::invalid_argument("Group4Fast output slots must be 2, 4 or 6");
    return uint32_t(std::stoul(value));
}
static void launch_combine_ep16_group4_fast(void* expert_out,void* send_counts,void* row_meta,
    void* group4_fast_source_plan,void* source_weights,void* owner_weights,void* y_out,void* peer_ptrs,
    int rank,int bs,int capacity_rows,int64_t peer_bytes,int cores,int ub_bytes,uint32_t fm_cores,void* stream,uint32_t sameplane) {
    const auto source=std::format(R"(
#include <deep_ep/impls/ep/ubx_combine_ep16_group4_fast.hpp>
using namespace deep_ep;
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_ep16_group4_fast_jit(
    __gm__ uint8_t* expert_out,__gm__ uint8_t* send_counts,__gm__ uint8_t* row_meta,
    __gm__ uint8_t* group4_fast_source_plan,__gm__ uint8_t* source_weights,__gm__ uint8_t* owner_weights,
    __gm__ uint8_t* y_out,__gm__ uint8_t* peer_ptrs,int32_t rank,int32_t bs,int32_t capacity_rows,int64_t peer_bytes) {{
    ubx_combine_ep16::group4_fast::RunGroup4Fast<{},{}>(expert_out,send_counts,row_meta,group4_fast_source_plan,
        source_weights,owner_weights,y_out,peer_ptrs,rank,bs,capacity_rows,peer_bytes,OrdinaryCoreContext());
}}
static void __instantiate_kernel() {{auto p=reinterpret_cast<void*>(&combine_ep16_group4_fast_jit);(void)p;}}
)",fm_cores,ub_bytes);
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags=combine_ep16_flags(0U);
    options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_DIRECT_SEND_WIRES=16");
    options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK="+std::to_string(combine_ep16_group4_fast_plan_mask()));
    options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE="+std::to_string(combine_ep16_group4_fast_tight_probe()));
    options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS="+std::to_string(combine_ep16_group4_fast_output_slots()));
    options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE="+std::to_string(sameplane));
    const auto kernel=jit->compile("combine_ep16_group4_fast",source,options);
    deep_jit::ascend::LaunchOptions launch;
    launch.stream=static_cast<aclrtStream>(stream);launch.num_blocks=cores;launch.num_ubuf_bytes=ub_bytes;
    jit->launch(kernel,launch,expert_out,send_counts,row_meta,group4_fast_source_plan,source_weights,
        owner_weights,y_out,peer_ptrs,rank,bs,capacity_rows,peer_bytes);
}
} // namespace deep_ep
