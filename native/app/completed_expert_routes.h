// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "online_expert_verification.h"

namespace qwen_app {
inline constexpr std::uint32_t expert_route_layers = 48;
inline constexpr std::uint32_t qwen4_expert_route_layers = 40;
inline constexpr std::uint32_t expert_route_capacity = 4608;
struct CompletedExpertRoute {
    std::uint8_t layer = 0, tokens = 0, experts = 10;
    std::array<std::uint16_t, 320> ids{};
};
class ExpertRouteCaptureError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
void configure_completed_expert_route_geometry(std::uint32_t trunk_layers, std::uint32_t top_k, std::uint32_t n_expert);
void begin_completed_expert_routes();
std::vector<CompletedExpertRoute> finish_completed_expert_routes(std::uint64_t completed_process_calls);
bool completed_expert_routes_pending();
std::uint32_t completed_expert_route_cursor();
void compare_completed_expert_route_ranges(std::uint32_t first, std::uint32_t second, std::uint32_t count);
void quarantine_completed_expert_routes();
SingleTokenExpertRoutes last_completed_single_token_routes();
} // namespace qwen_app

extern "C" bool qwen_completed_routes_is_active() noexcept;
extern "C" bool qwen_app_route_event_is_latched() noexcept;
extern "C" void qwen_m2b_note_fused_router_layer() noexcept;
extern "C" std::uint64_t qwen_m2b_fused_router_layer_count() noexcept;
