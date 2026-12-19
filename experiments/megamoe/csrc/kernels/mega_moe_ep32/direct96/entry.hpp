// Copyright (c) 2026, Lu Lu
#pragma once

#if !defined(DEEPEP_EP32_N256) || !defined(DEEPEP_EP32_BS96) || \
    !defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825) || defined(DEEPEP_MEGAMOE_TIMER)
#error "Direct BS96 requires the native HNS N256 performance kernel"
#endif
#define DEEPEP_EP32_DIRECT96 1
#include "basic_api/kernel_basic_intf.h"
#include "layout.hpp"
#include "kernels/mega_moe_common/common/mega_moe_constants.hpp"

#include "kernels/mega_moe/mega_moe_entry.hpp"
