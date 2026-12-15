// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <vector>
#include <cstdint>
#include <stdexcept>
namespace qwen_app {
class DecodePrefillProtection {
    std::size_t total_layers_ = 49;
    std::size_t trunk_layers_ = 48;
    std::size_t experts_ = 512;
    std::vector<int> recent_, committed_;
    std::vector<bool> protected_ = std::vector<bool>(49 * 512, false);
    bool enabled_ = false;
public:
    DecodePrefillProtection() {
        recent_.reserve(1536);
        committed_.reserve(1536);
    }
    void configure(std::size_t total_layers, std::size_t trunk_layers, std::size_t experts) {
        if (!total_layers || !trunk_layers || trunk_layers > total_layers || !experts ||
            total_layers > 64 || experts > 512) {
            throw std::invalid_argument("Invalid decode/prefill protection geometry");
        }
        total_layers_ = total_layers;
        trunk_layers_ = trunk_layers;
        experts_ = experts;
        recent_.clear();
        committed_.clear();
        protected_.assign(total_layers_ * experts_, false);
        enabled_ = false;
    }
    void begin(bool enabled, bool clear) {
        enabled_ = enabled;
        if (clear) committed_.clear();
        std::fill(protected_.begin(), protected_.end(), false);
        if (enabled) {
            for (int key : committed_) {
                protected_.at(std::size_t(key)) = true;
            }
        }
        recent_.clear();
    }
    void observe(int layer, const std::vector<int> & ids, bool decode) {
        if (!decode) return;
        for (int id : ids) {
            if (layer < 0 || std::size_t(layer) >= trunk_layers_ || id < 0 || std::size_t(id) >= experts_) {
                throw std::invalid_argument("Decode history key exceeds source geometry");
            }
            const int key = layer * static_cast<int>(experts_) + id;
            auto it = std::find(recent_.begin(), recent_.end(), key);
            if (it != recent_.end()) recent_.erase(it);
            else if (recent_.size() == 1536) recent_.erase(recent_.begin());
            recent_.push_back(key);
        }
    }
    void commit() { committed_ = recent_; }
    const std::vector<bool> * keys(bool decode) const { return enabled_ && !decode ? &protected_ : nullptr; }
};
}
