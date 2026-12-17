// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <stdexcept>

namespace qwen_app {
// Validate both directions without changing eviction history or slot ownership.
// Supports Qwen4-35B-A3B (40 trunk layers, 256 experts) and legacy 48-layer / 512-expert fixtures.
template<class LRU>
std::uint64_t validate_retained_weight_cache(const LRU & lru, unsigned layers,
                                             unsigned selected) {
    const unsigned ne = static_cast<unsigned>(lru.n_expert);
    const std::size_t total_maps = lru.slot_map.size();
    const bool geom_ok =
        ((layers == 40u || layers == 41u || layers == 20u || layers == 21u) &&
         ne == 256u && (total_maps == 40u || total_maps == 41u)) ||
        (layers == 48u && ne == 512u && total_maps == 49u);
    if (!geom_ok || lru.n_slots != int(selected) ||
        lru.key_of.size() != selected ||
        lru.prev.size() != selected || lru.next.size() != selected ||
        lru.is_protected.size() != selected || lru.seen.size() != ne) {
        throw std::runtime_error("Retained weight cache geometry changed");
    }
    unsigned maps = 0;
    for (unsigned layer = 0; layer < total_maps; ++layer) {
        const auto * map = lru.slot_map[layer];
        if (!map) continue;
        ++maps;
        for (unsigned expert = 0; expert < ne; ++expert) {
            const int slot = map[expert];
            if (slot < -1 || slot >= int(selected) ||
                (slot >= 0 && lru.key_of[slot] != int(layer * ne + expert))) {
                throw std::runtime_error("Retained weight lookup lost its owner");
            }
        }
    }
    if (maps != layers) throw std::runtime_error("Retained cache lost a trunk map");
    std::uint64_t occupied = 0;
    const int max_key = static_cast<int>(total_maps * ne);
    for (unsigned slot = 0; slot < selected; ++slot) {
        const int key = lru.key_of[slot];
        if (key == -1) continue;
        if (key < 0 || key >= max_key || !lru.slot_map[unsigned(key) / ne] ||
            lru.slot_map[unsigned(key) / ne][unsigned(key) % ne] != int(slot)) {
            throw std::runtime_error("Retained weight slot lost its lookup");
        }
        ++occupied;
    }
    return occupied;
}
}
