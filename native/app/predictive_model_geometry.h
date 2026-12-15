// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
namespace qwen_app {
inline bool original_predictive_model_geometry(std::uint32_t trunk, std::uint32_t total,
        std::uint32_t mtp, std::uint32_t experts, std::uint32_t selected) {
    // Support Qwen4-35B-A3B (40 trunk layers, 256 experts, top-8, with or without skipped MTP block)
    // as well as legacy 48-layer / 512-expert / top-10 contract fixtures.
    if (trunk == 40 && (total == 40 || total == 41) && (mtp == 0 || mtp == 1) &&
        experts == 256 && selected == 8) {
        return true;
    }
    return trunk == 48 && total == 49 && mtp == 1 && experts == 512 && selected == 10;
}
}
