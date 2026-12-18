// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace qwen_app {
class DecodePrefillProtection {
#if defined(QWEN4_NATIVE_TITLE)
    static constexpr std::size_t kRecentCap = 2560u;
#else
    static constexpr std::size_t kRecentCap = 1536u;
#endif
    std::size_t total_layers_ = 49;
    std::size_t trunk_layers_ = 48;
    std::size_t experts_ = 512;
    std::vector<int> prev_ = std::vector<int>(49 * 512, -1);
    std::vector<int> next_ = std::vector<int>(49 * 512, -1);
    std::vector<std::uint8_t> in_recent_ = std::vector<std::uint8_t>(49 * 512, 0u);
    int head_ = -1;
    int tail_ = -1;
    std::size_t recent_count_ = 0;
    std::vector<int> recent_, committed_;
    std::vector<bool> protected_ = std::vector<bool>(49 * 512, false);
    bool enabled_ = false;

    void clear_recent() noexcept {
        int cur = head_;
        while (cur >= 0) {
            const int nxt = next_[std::size_t(cur)];
            in_recent_[std::size_t(cur)] = 0u;
            prev_[std::size_t(cur)] = -1;
            next_[std::size_t(cur)] = -1;
            cur = nxt;
        }
        head_ = -1;
        tail_ = -1;
        recent_count_ = 0;
    }

    void unlink_node(int key) noexcept {
        const int p = prev_[std::size_t(key)];
        const int n = next_[std::size_t(key)];
        if (p >= 0) next_[std::size_t(p)] = n;
        else head_ = n;
        if (n >= 0) prev_[std::size_t(n)] = p;
        else tail_ = p;
        prev_[std::size_t(key)] = -1;
        next_[std::size_t(key)] = -1;
        in_recent_[std::size_t(key)] = 0u;
        --recent_count_;
    }

    void push_tail(int key) noexcept {
        prev_[std::size_t(key)] = tail_;
        next_[std::size_t(key)] = -1;
        if (tail_ >= 0) next_[std::size_t(tail_)] = key;
        else head_ = key;
        tail_ = key;
        in_recent_[std::size_t(key)] = 1u;
        ++recent_count_;
    }

public:
    DecodePrefillProtection() {
        recent_.reserve(kRecentCap);
        committed_.reserve(kRecentCap);
    }
    void configure(std::size_t total_layers, std::size_t trunk_layers, std::size_t experts) {
        if (!total_layers || !trunk_layers || trunk_layers > total_layers || !experts ||
            total_layers > 64 || experts > 512) {
            throw std::invalid_argument("Invalid decode/prefill protection geometry");
        }
        total_layers_ = total_layers;
        trunk_layers_ = trunk_layers;
        experts_ = experts;
        const std::size_t total_keys = total_layers_ * experts_;
        prev_.assign(total_keys, -1);
        next_.assign(total_keys, -1);
        in_recent_.assign(total_keys, 0u);
        head_ = -1;
        tail_ = -1;
        recent_count_ = 0;
        committed_.clear();
        protected_.assign(total_keys, false);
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
        clear_recent();
    }
    void observe(int layer, const std::vector<int> & ids, bool decode) {
        if (!decode) return;
        for (int id : ids) {
            if (layer < 0 || std::size_t(layer) >= trunk_layers_ || id < 0 || std::size_t(id) >= experts_) {
                throw std::invalid_argument("Decode history key exceeds source geometry");
            }
            const int key = layer * static_cast<int>(experts_) + id;
            if (in_recent_[std::size_t(key)]) {
                if (tail_ == key) continue;
                unlink_node(key);
            } else if (recent_count_ >= kRecentCap && head_ >= 0) {
                unlink_node(head_);
            }
            push_tail(key);
        }
    }
    void commit() {
        recent_.clear();
        for (int cur = head_; cur >= 0; cur = next_[std::size_t(cur)]) {
            recent_.push_back(cur);
        }
        committed_ = recent_;
    }
    const std::vector<bool> * keys(bool decode) const { return enabled_ && !decode ? &protected_ : nullptr; }
};
}
