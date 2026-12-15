// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace qwen4_app {

struct Qwen4ArchitectureConstants {
    static constexpr unsigned vocab_size = 248320;
    static constexpr unsigned hidden_size = 2048;
    static constexpr unsigned moe_intermediate_size = 512;
    static constexpr unsigned trunk_layers = 40;
    static constexpr unsigned total_layers_with_mtp = 41;
    static constexpr unsigned gdn_layers = 30;
    static constexpr unsigned qsa_layers = 10;
    static constexpr unsigned experts = 256;
    static constexpr unsigned experts_per_tok = 8;
    static constexpr unsigned total_routed_experts = trunk_layers * experts; // 10,240
    static constexpr std::uint64_t matrix_values =
        static_cast<std::uint64_t>(hidden_size) * moe_intermediate_size; // 1,048,576 (2^20)
    static constexpr std::uint64_t params_per_expert = 3 * matrix_values; // 3,145,728
    static constexpr std::uint64_t o_direct_alignment = 16384; // PS5 16 KiB Direct I/O page
    static constexpr std::uint64_t max_ps5_direct_bank_bytes = 2133522432ull; // <= 1.987 GiB < 2.00 GiB
    static constexpr std::uint64_t os_direct_reserve_floor_bytes = 1024ull << 20;
    static constexpr std::uint64_t os_flexible_reserve_floor_bytes = 264ull << 20;
    static constexpr std::uint64_t ple_conv1d_bf16_bytes = 4ull * 4ull * hidden_size * 2ull; // 65,536 B
    static constexpr char residency_magic[9] = "Q4MOER01";
    static constexpr char ssd_prefix_magic[9] = "Q4PXSSD1";
};

// Profile A (Primary Production Target):
// Routed Experts in Q4_0 (4.5 bpw) + All Resident Matrices in Q8_0 + BF16 PLE/Embd + Top-8 Routing.
// Because 2048 * 512 = 1,048,576, each Q4_0 matrix is 32,768 * 18 = 589,824 B = 36 * 16,384 B
// (exact 16 KiB O_DIRECT multiple with 0 padding bytes).
struct Qwen4ExpertQ4BundleLayout {
    static constexpr char bundle_magic[9] = "Q4EXQ401";
    static constexpr std::uint64_t alignment = Qwen4ArchitectureConstants::o_direct_alignment;
    static constexpr std::uint64_t part_limit = 512ull << 20;
    static constexpr std::uint64_t block_values = 32;
    static constexpr std::uint64_t block_bytes = 18;
    static constexpr std::uint64_t matrix_q4_bytes =
        (Qwen4ArchitectureConstants::matrix_values / block_values) * block_bytes; // 589,824 B

    static constexpr std::array<std::uint64_t, 3> role_bytes{
        matrix_q4_bytes, matrix_q4_bytes, matrix_q4_bytes};
    static constexpr std::array<std::uint64_t, 3> role_offsets{
        0, matrix_q4_bytes, 2 * matrix_q4_bytes};
    static constexpr std::uint64_t payload_bytes = 3 * matrix_q4_bytes; // 1,769,472 B (1,728 KiB)
    static constexpr std::uint64_t stride = payload_bytes;              // 0 padding bytes needed

    static constexpr unsigned layers = Qwen4ArchitectureConstants::trunk_layers; // 40
    static constexpr unsigned experts = Qwen4ArchitectureConstants::experts;     // 256
    static constexpr unsigned bundles_per_part = experts;                        // 256 (432.0 MiB/part)
    static constexpr unsigned parts_per_layer = 1;
    static constexpr unsigned total_parts = layers * parts_per_layer;            // 40 parts

    // Direct-RAM bank configurations (each bank strictly < 1.987 GiB):
    static constexpr unsigned slots_per_bank_3bank = 1152; // 1,152 * 1,769,472 = 2,038,431,744 B (1.898 GiB)
    static constexpr unsigned active_slots_3bank = 3 * slots_per_bank_3bank; // 3,456 / 10,240 (33.75%)
    static constexpr unsigned slots_per_bank_4bank = 1024; // 1,024 * 1,769,472 = 1,811,939,328 B (1.6875 GiB)
    static constexpr unsigned active_slots_4bank = 4 * slots_per_bank_4bank; // 4,096 / 10,240 (40.00%)

    struct Location {
        unsigned part;
        std::uint64_t offset;
        std::uint64_t bytes;
    };

    static constexpr Location locate(unsigned layer, unsigned expert) {
        if (layer >= layers || expert >= experts) {
            throw std::out_of_range("Qwen4 Q4_0 layer or expert index out of range");
        }
        return {layer, static_cast<std::uint64_t>(expert) * stride, stride};
    }

    static constexpr std::uint64_t part_bytes(unsigned part) {
        if (part >= total_parts) {
            throw std::out_of_range("Qwen4 Q4_0 bundle part out of range");
        }
        return static_cast<std::uint64_t>(experts) * stride;
    }

    static constexpr std::uint64_t role_offset(unsigned role) {
        if (role >= role_offsets.size()) {
            throw std::out_of_range("Qwen4 expert role index out of range");
        }
        return role_offsets[role];
    }
};

// Profile B (High-Residency Speed Comparison Arm):
// Routed Experts in Gate/Up Q2_K (84 B / 256) + Down Q2_0 MSE (72 B / 256).
// Gate/Up = 344,064 B (21 * 16,384 B), Down = 294,912 B (18 * 16,384 B), stride = 983,040 B (0 padding).
struct Qwen4ExpertQ2BundleLayout {
    static constexpr char bundle_magic[9] = "Q4EXQ201";
    static constexpr std::uint64_t alignment = Qwen4ArchitectureConstants::o_direct_alignment;
    static constexpr std::uint64_t part_limit = 512ull << 20;
    static constexpr std::uint64_t gate_up_q2k_bytes =
        (Qwen4ArchitectureConstants::matrix_values / 256) * 84; // 344,064 B
    static constexpr std::uint64_t down_q2_0_bytes =
        (Qwen4ArchitectureConstants::matrix_values / 64) * 18;  // 294,912 B

    static constexpr std::array<std::uint64_t, 3> role_bytes{
        gate_up_q2k_bytes, gate_up_q2k_bytes, down_q2_0_bytes};
    static constexpr std::array<std::uint64_t, 3> role_offsets{
        0, gate_up_q2k_bytes, 2 * gate_up_q2k_bytes};
    static constexpr std::uint64_t payload_bytes =
        2 * gate_up_q2k_bytes + down_q2_0_bytes; // 983,040 B (960 KiB)
    static constexpr std::uint64_t stride = payload_bytes; // 0 padding bytes needed

    static constexpr unsigned layers = Qwen4ArchitectureConstants::trunk_layers; // 40
    static constexpr unsigned experts = Qwen4ArchitectureConstants::experts;     // 256
    static constexpr unsigned bundles_per_part = experts;                        // 256 (240.0 MiB/part)
    static constexpr unsigned parts_per_layer = 1;
    static constexpr unsigned total_parts = layers * parts_per_layer;            // 40 parts

    static constexpr unsigned slots_per_bank_3bank = 2048; // 2,048 * 983,040 = 2,013,265,920 B (1.875 GiB)
    static constexpr unsigned active_slots_3bank = 3 * slots_per_bank_3bank; // 6,144 / 10,240 (60.00%)

    struct Location {
        unsigned part;
        std::uint64_t offset;
        std::uint64_t bytes;
    };

    static constexpr Location locate(unsigned layer, unsigned expert) {
        if (layer >= layers || expert >= experts) {
            throw std::out_of_range("Qwen4 Q2 layer or expert index out of range");
        }
        return {layer, static_cast<std::uint64_t>(expert) * stride, stride};
    }

    static constexpr std::uint64_t part_bytes(unsigned part) {
        if (part >= total_parts) {
            throw std::out_of_range("Qwen4 Q2 bundle part out of range");
        }
        return static_cast<std::uint64_t>(experts) * stride;
    }

    static constexpr std::uint64_t role_offset(unsigned role) {
        if (role >= role_offsets.size()) {
            throw std::out_of_range("Qwen4 expert role index out of range");
        }
        return role_offsets[role];
    }
};

static_assert(Qwen4ExpertQ4BundleLayout::matrix_q4_bytes % Qwen4ArchitectureConstants::o_direct_alignment == 0,
              "Qwen4 Q4_0 matrix must be 16 KiB O_DIRECT aligned");
static_assert(Qwen4ExpertQ4BundleLayout::stride == 1769472ull,
              "Qwen4 Q4_0 expert slot stride must equal 1,769,472 bytes");
static_assert(Qwen4ExpertQ4BundleLayout::experts * Qwen4ExpertQ4BundleLayout::stride <= Qwen4ExpertQ4BundleLayout::part_limit,
              "One Qwen4 Q4_0 layer must fit in a single <= 512 MiB bundle part");
static_assert(static_cast<std::uint64_t>(Qwen4ExpertQ4BundleLayout::slots_per_bank_3bank) *
                  Qwen4ExpertQ4BundleLayout::stride <= Qwen4ArchitectureConstants::max_ps5_direct_bank_bytes,
              "Qwen4 Q4_0 3-bank allocation must remain within PS5 Direct bank bound");
static_assert(static_cast<std::uint64_t>(Qwen4ExpertQ4BundleLayout::slots_per_bank_4bank) *
                  Qwen4ExpertQ4BundleLayout::stride <= Qwen4ArchitectureConstants::max_ps5_direct_bank_bytes,
              "Qwen4 Q4_0 4-bank allocation must remain within PS5 Direct bank bound");

static_assert(Qwen4ExpertQ2BundleLayout::gate_up_q2k_bytes % Qwen4ArchitectureConstants::o_direct_alignment == 0,
              "Qwen4 Q2_K Gate/Up matrix must be 16 KiB O_DIRECT aligned");
static_assert(Qwen4ExpertQ2BundleLayout::down_q2_0_bytes % Qwen4ArchitectureConstants::o_direct_alignment == 0,
              "Qwen4 Q2_0 Down matrix must be 16 KiB O_DIRECT aligned");
static_assert(Qwen4ExpertQ2BundleLayout::stride == 983040ull,
              "Qwen4 Q2 expert slot stride must equal 983,040 bytes");
static_assert(static_cast<std::uint64_t>(Qwen4ExpertQ2BundleLayout::slots_per_bank_3bank) *
                  Qwen4ExpertQ2BundleLayout::stride <= Qwen4ArchitectureConstants::max_ps5_direct_bank_bytes,
              "Qwen4 Q2 3-bank allocation must remain within PS5 Direct bank bound");

} // namespace qwen4_app
