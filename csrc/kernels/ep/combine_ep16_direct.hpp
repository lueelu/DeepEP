// Direct launcher keeps the same SDK identity and reports its own profiler entry.
#pragma once
#include "combine_ep16.hpp"
namespace deep_ep {
static uint32_t combine_ep16_direct_send_cores() {
    const char* raw=std::getenv("DEEPEP_UBX_EP16_DIRECT_SEND_CORES");
    const std::string value=raw?raw:"24";
    if(value!="24" && value!="28")throw std::invalid_argument("Direct send cores must be 24 or 28");
    return value=="24"?24U:28U;
}
static uint32_t combine_ep16_direct_send_wires(){
    const char* raw=std::getenv("DEEPEP_UBX_EP16_DIRECT_SEND_WIRES");
    const std::string value=raw?raw:"0";
    if(value!="0" && value!="6" && value!="8" && value!="12" && value!="16")
        throw std::invalid_argument("Direct send wire experiment must be 0,6,8,12,16");
    return uint32_t(std::stoul(value));
}
static bool combine_ep16_direct_flat_send(){
    const char* raw=std::getenv("DEEPEP_UBX_EP16_DIRECT_FLAT_SEND");
    const std::string value=raw?raw:"0";
    if(value!="0" && value!="1")throw std::invalid_argument("Direct flat-send experiment must be 0 or 1");
    return value=="1";
}
static bool combine_ep16_direct_startup_option(const char* name){
    const char* raw=std::getenv(name);const std::string value=raw?raw:"0";
    if(value!="0" && value!="1")throw std::invalid_argument(std::string(name)+" must be 0 or 1");
    return value=="1";
}
static void launch_combine_ep16_direct(void* expert_out,void* send_counts,void* row_meta,
    void* source_plan,void* source_weights,void* y_out,void* peer_ptrs,
    int rank,int bs,int capacity_rows,int64_t peer_bytes,int cores,int ub_bytes,uint32_t send_cores,void* stream) {
    const bool entry_read=combine_ep16_direct_startup_option("DEEPEP_UBX_EP16_DIRECT_ENTRY_READ");
    const bool early_credit=combine_ep16_direct_startup_option("DEEPEP_UBX_EP16_DIRECT_EARLY_CREDIT");
    const bool remote_first=combine_ep16_direct_startup_option("DEEPEP_UBX_EP16_DIRECT_REMOTE_FIRST");
    if((entry_read || early_credit || remote_first) && (bs!=32 || send_cores!=24U))
        throw std::invalid_argument("Direct startup experiments require BS32 and 24 Send cores");
    const bool flat_send=combine_ep16_direct_flat_send();
    if(flat_send && bs!=32)throw std::invalid_argument("Direct flat-send experiment is BS32-only");
    const auto source=std::format(R"(
#include <deep_ep/impls/ep/ubx_combine_ep16_direct.hpp>
using namespace deep_ep;
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_ep16_direct_jit(
    __gm__ uint8_t* expert_out,__gm__ uint8_t* send_counts,__gm__ uint8_t* row_meta,
    __gm__ uint8_t* source_plan,__gm__ uint8_t* source_weights,__gm__ uint8_t* y_out,
    __gm__ uint8_t* peer_ptrs,int32_t rank,int32_t bs,int32_t capacity_rows,int64_t peer_bytes) {{
    ubx_combine_ep16::direct::RunDirect<{},{}>(expert_out,send_counts,row_meta,source_plan,
        source_weights,y_out,peer_ptrs,rank,bs,capacity_rows,peer_bytes,OrdinaryCoreContext());
}}
static void __instantiate_kernel() {{ auto p=reinterpret_cast<void*>(&combine_ep16_direct_jit);(void)p; }}
)",send_cores,ub_bytes);
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags=combine_ep16_flags(0U);
    options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_DIRECT_SEND_WIRES="+std::to_string(combine_ep16_direct_send_wires()));
    options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_DIRECT_FLAT_SEND="+std::to_string(flat_send?1U:0U));
    options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_DIRECT_EARLY_CREDIT="+std::to_string(early_credit?1U:0U));
    options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_DIRECT_REMOTE_FIRST="+std::to_string(remote_first?1U:0U));
    options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_DIRECT_ENTRY_READ="+std::to_string(entry_read?1U:0U));
    const char* validate=std::getenv("DEEPEP_UBX_EP16_DIRECT_VALIDATE_METADATA");
    if(validate && std::string(validate)=="1")
        options.extra_bisheng_flags.push_back("-DDEEPEP_UBX_EP16_DIRECT_VALIDATE_METADATA=1");
    const auto kernel=jit->compile("combine_ep16_direct",source,options);
    deep_jit::ascend::LaunchOptions launch;
    launch.stream=static_cast<aclrtStream>(stream);launch.num_blocks=cores;launch.num_ubuf_bytes=ub_bytes;
    jit->launch(kernel,launch,expert_out,send_counts,row_meta,source_plan,source_weights,y_out,
        peer_ptrs,rank,bs,capacity_rows,peer_bytes);
}
} // namespace deep_ep
