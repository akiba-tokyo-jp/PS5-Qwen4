// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

extern "C" void qwen_ple_fusion_stats(std::uint64_t * out_precast_graph_hits, std::uint64_t * out_joined_kv_graph_hits);
