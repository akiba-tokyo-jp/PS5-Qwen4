// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
namespace qwen_app {
// Active Direct-RAM MoE slot quota across the 3 role banks:
// - Qwen4-35B-A3B (40 layers, 256 experts): [2048, 6144] slots (Profile A Q4_0 = 3,456; Profile B Q2 = 6,144)
// - Legacy 48-layer / 512-expert fixture: [3072, 3968] slots
// Only empty CPU metadata changes during reset; no GPU bank is allocated or released.
template<class LRU> std::uint64_t reset_resident_output_Q8_cache(LRU & lru, unsigned layers, unsigned selected) {
    const unsigned ne = static_cast<unsigned>(lru.n_expert);
    const std::size_t total_maps = lru.slot_map.size();
    const bool qwen4_ok = ((layers == 40u || layers == 41u || layers == 20u || layers == 21u) &&
                           ne == 256u && (total_maps == 40u || total_maps == 41u) &&
                           selected >= 1024u && selected <= 6144u &&
                           lru.n_slots >= 1024 && lru.n_slots <= 6144);
    const bool legacy_ok = (layers == 48u && ne == 512u && total_maps == 49u &&
                            selected >= 3072u && selected <= 3968u &&
                            lru.n_slots >= 3072 && lru.n_slots <= 3968);
    if ((!qwen4_ok && !legacy_ok) ||
        lru.key_of.size() != std::size_t(lru.n_slots) ||
        lru.prev.size() != lru.key_of.size() || lru.next.size() != lru.key_of.size() ||
        lru.is_protected.size() != lru.key_of.size() || lru.seen.size() != ne) {
        throw std::runtime_error("Resident output Q8 quota escaped its admitted metadata geometry");
    }
    std::uint64_t occupied = 0;
    unsigned maps = 0;
    for (unsigned layer = 0; layer < total_maps; ++layer) {
        const auto * map = lru.slot_map[layer];
        if (!map) continue;
        ++maps;
        for (unsigned expert = 0; expert < ne; ++expert) {
            const auto slot = map[expert];
            if (slot < -1 || slot >= lru.n_slots ||
                (slot >= 0 && lru.key_of[slot] != int(layer * ne + expert))) {
                throw std::runtime_error("Output Q8 cache lookup is inconsistent before reset");
            }
        }
    }
    if (maps != layers) throw std::runtime_error("Every original trunk lookup must remain bound");
    const int max_key = static_cast<int>(total_maps * ne);
    for (int slot = 0; slot < lru.n_slots; ++slot) {
        const auto key = lru.key_of[slot];
        if (key < 0) {
            if (key != -1) throw std::runtime_error("Invalid empty output Q8 cache key");
            continue;
        }
        if (key >= max_key || !lru.slot_map[unsigned(key) / ne] ||
            lru.slot_map[unsigned(key) / ne][unsigned(key) % ne] != slot) {
            throw std::runtime_error("Output Q8 cache slot is inconsistent before reset");
        }
        ++occupied;
    }
    for (auto * map : lru.slot_map) if (map) std::fill_n(map, ne, -1);
    const auto bindings = lru.slot_map;
    lru.init(int(total_maps), int(ne), int(selected), int(layers));
    if (lru.slot_map.size() != bindings.size() || lru.n_slots != int(selected)) {
        throw std::runtime_error("Empty Q8 metadata reinitialization changed its shape");
    }
    std::copy(bindings.begin(), bindings.end(), lru.slot_map.begin());
    for (auto * map : lru.slot_map) {
        if (map) {
            for (unsigned e = 0; e < ne; ++e) {
                if (map[e] != -1) throw std::runtime_error("A Q8 quota switch retained an occupied lookup");
            }
        }
    }
    return occupied;
}
}
