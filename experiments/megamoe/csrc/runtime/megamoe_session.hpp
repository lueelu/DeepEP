// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "runtime/session.hpp"

namespace deepep::megamoe {

std::unique_ptr<Session> create_runtime(int rank, int size, uint64_t bytes, const std::string& endpoint,
                                        unsigned timeout, bool bf16 = false, const std::string& backend = "mte");

}  // namespace deepep::megamoe
