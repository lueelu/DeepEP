// Adapted from TileXR RdmaDeviceDetail::Sync (443c0696).
#pragma once
#include "kernel_operator.h"
namespace deep_ep { namespace ubx_native {
template <AscendC::HardEvent Event>
__aicore__ inline void Sync() {
    const int32_t id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(Event));
    AscendC::SetFlag<Event>(id);
    AscendC::WaitFlag<Event>(id);
}
}} // namespace deep_ep::ubx_native
