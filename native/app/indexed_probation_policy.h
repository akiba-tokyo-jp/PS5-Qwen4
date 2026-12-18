// SPDX-License-Identifier: MIT
#pragma once
#include "expert_temporal_probation.h"
#include <array>
#include <set>
#include <tuple>

namespace qwen_app {
// Equivalent to TemporalProbationPolicy at window0. Each resident has one
// ordered metadata node. No weight, source lease or GPU state is retained here.
class IndexedProbationPolicy {
    using Entry=std::tuple<bool,std::uint64_t,std::int32_t>;
    std::size_t experts_=0,slots_=0,cached_layers_=0,routes_=0;
    std::uint64_t tick_=0;
    std::vector<std::uint32_t> counts_;
    std::vector<std::uint64_t> recency_;
    std::vector<std::int32_t> keys_,locations_;
    std::vector<std::set<Entry>> layers_;
    std::set<std::int32_t> empty_;
    Entry entry(std::size_t key,std::int32_t slot)const{return {counts_[key]>=2,recency_[key],slot};}
    void erase(std::size_t key,std::int32_t slot){
        if(layers_.at(key/experts_).erase(entry(key,slot))!=1)
            throw std::logic_error("Indexed resident metadata is inconsistent");
    }
public:
    void set_eviction_policy(ExpertEvictionPolicy policy){
        if(policy!=ExpertEvictionPolicy::two_touch_probation||tick_||routes_||temporal_probation_window)
            throw std::invalid_argument("Indexed policy requires fresh window0 probation");
    }
    void reset(std::size_t layers,std::size_t experts,std::size_t slots,std::size_t cached_layers){
        if(!layers||!experts||!slots||!cached_layers||cached_layers>layers||layers>std::size_t(INT32_MAX)/experts||temporal_probation_window)
            throw std::invalid_argument("Invalid indexed cache geometry");
        experts_=experts;slots_=slots;cached_layers_=cached_layers;routes_=0;tick_=0;
        counts_.assign(layers*experts,0);recency_.assign(layers*experts,0);
        keys_.assign(slots,-1);locations_.assign(layers*experts,-1);layers_.clear();layers_.resize(layers);
        empty_.clear();for(std::size_t slot=0;slot<slots;++slot)empty_.insert(std::int32_t(slot));
    }
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#endif
    void observe(std::int32_t layer,const std::vector<std::int32_t>&ids){
        observe_raw(layer, ids.data(), ids.size());
    }
    void observe_raw(std::int32_t layer, const std::int32_t * ids_ptr, std::size_t n_ids){
        if (!ids_ptr || n_ids == 0u) return;
        ++tick_;
#if defined(QWEN4_NATIVE_TITLE)
        const bool is_prefill_batch = (n_ids > 32u);
        if (is_prefill_batch) {
            std::array<std::uint16_t, 512> batch_freq{};
            for (std::size_t i = 0u; i < n_ids; ++i) {
                const auto id = ids_ptr[i];
                if (id >= 0 && std::size_t(id) < experts_ && id < 512) {
                    if (batch_freq[std::size_t(id)] < 65535u) ++batch_freq[std::size_t(id)];
                }
            }
            // Top-8 across n_tokens = n_ids / 8: uniform random frequency is n_tokens * (8/256) = n_tokens / 32.
            // Promote genuine topic-core prompt experts (>= ~2.3x uniform random, min 4 hits) directly to Protected (count >= 2)!
            const std::size_t n_tokens = std::max<std::size_t>(1u, n_ids / 8u);
            const std::uint16_t hot_thresh = static_cast<std::uint16_t>(std::max<std::size_t>(4u, (n_tokens + 13u) / 14u));
            const std::uint16_t super_thresh = static_cast<std::uint16_t>(std::max<std::size_t>(8u, (n_tokens + 6u) / 7u));
            for (std::size_t e = 0u; e < experts_ && e < 512u; ++e) {
                const std::uint16_t f = batch_freq[e];
                if (f == 0u) continue;
                const auto key = std::size_t(layer) * experts_ + e;
                const auto slot = locations_.at(key);
                if (slot >= 0) erase(key, slot);
                if (f >= super_thresh) {
                    if (counts_[key] < UINT32_MAX - 2u) counts_[key] = std::max<std::uint32_t>(counts_[key] + 1u, 3u);
                } else if (f >= hot_thresh) {
                    if (counts_[key] < 2u) counts_[key] = 2u;
                } else {
                    if (counts_[key] == 0u) counts_[key] = 1u;
                }
                recency_[key] = tick_ + (f >= hot_thresh ? 1ull : 0ull);
                if (slot >= 0) layers_[key / experts_].insert(entry(key, slot));
            }
        } else {
            for (std::size_t i = 0u; i < n_ids; ++i) {
                const auto id = ids_ptr[i];
                const auto key = std::size_t(layer) * experts_ + std::size_t(id);
                const auto slot = locations_.at(key);
                if (slot >= 0) erase(key, slot);
                if (counts_[key] != UINT32_MAX) ++counts_[key];
                recency_[key] = tick_;
                if (slot >= 0) layers_[key / experts_].insert(entry(key, slot));
            }
        }
#else
        for(std::size_t i=0u;i<n_ids;++i){const auto id=ids_ptr[i];const auto key=std::size_t(layer)*experts_+id;const auto slot=locations_.at(key);
            if(slot>=0)erase(key,slot);
            if(counts_[key]!=UINT32_MAX)++counts_[key];recency_[key]=tick_;
            if(slot>=0)layers_[key/experts_].insert(entry(key,slot));
        }
#endif
#if defined(QWEN4_NATIVE_TITLE)
        constexpr std::size_t kDecayRoutes = 16384u;
#else
        constexpr std::size_t kDecayRoutes = 4096u;
#endif
        if(++routes_==kDecayRoutes){
            for(auto&count:counts_)count/=2;routes_=0;
            for(auto&layer_set:layers_)layer_set.clear();
            for(std::size_t slot=0;slot<keys_.size();++slot)if(keys_[slot]>=0)
                layers_[keys_[slot]/experts_].insert(entry(keys_[slot],std::int32_t(slot)));
        }
    }
    void replaced(std::int32_t slot,std::int32_t previous,std::int32_t next){
        if(slot<0||std::size_t(slot)>=slots_||keys_[slot]!=previous||next<0||std::size_t(next)>=locations_.size()||locations_[next]>=0)
            throw std::invalid_argument("Indexed replacement is not an owned new resident");
        if(previous>=0){erase(previous,slot);locations_[previous]=-1;}else if(empty_.erase(slot)!=1)
            throw std::logic_error("Indexed empty slot is inconsistent");
        keys_[slot]=next;locations_[next]=slot;layers_[next/experts_].insert(entry(next,slot));
    }
    std::int32_t victim(const std::vector<std::int32_t>&keys,std::int32_t active,const std::vector<std::int32_t>&selected){
        return victim_avoiding(keys,active,selected,nullptr);
    }
    // Optional host-screened prefill preference. Original eligibility and the
    // original victim remain the fallback when every eligible key is protected.
    std::int32_t victim_avoiding(const std::vector<std::int32_t>&keys,std::int32_t active,
            const std::vector<std::int32_t>&selected,const std::vector<bool>*protected_keys){
        if(keys.size()!=slots_||selected.size()>slots_)return -1;
        if(protected_keys&&protected_keys->size()!=locations_.size())throw std::invalid_argument("Protection geometry differs");
        if(!empty_.empty())return *empty_.begin();
#if defined(QWEN4_NATIVE_TITLE)
        const auto floor=(slots_-selected.size())/(cached_layers_*2u);
#else
        const auto floor=(slots_-selected.size())/cached_layers_;
#endif
        bool have=false,have_unprotected=false;Entry best{},unprotected{};
        for(std::size_t layer=0;layer<layers_.size();++layer){
            const auto&tree=layers_[layer];if(layer!=std::size_t(active)&&tree.size()<=floor)continue;
            auto it=tree.begin();
            if(layer==std::size_t(active))while(it!=tree.end()&&std::find(selected.begin(),selected.end(),keys_[std::get<2>(*it)]%experts_)!=selected.end())++it;
            if(it!=tree.end()&&(!have||*it<best)){best=*it;have=true;}
            if(protected_keys){
                while(it!=tree.end()&&((*protected_keys)[keys_[std::get<2>(*it)]]||
                      (layer==std::size_t(active)&&std::find(selected.begin(),selected.end(),keys_[std::get<2>(*it)]%experts_)!=selected.end())))++it;
                if(it!=tree.end()&&(!have_unprotected||*it<unprotected)){unprotected=*it;have_unprotected=true;}
            }
        }return have_unprotected?std::get<2>(unprotected):(have?std::get<2>(best):-1);
    }
    std::uint32_t count(std::size_t key)const{return counts_.at(key);}
};
}
