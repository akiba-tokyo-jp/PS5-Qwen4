// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#if (defined(__PROSPERO__) || defined(__ORBIS__) || __has_include(<ps5platform/kernel.h>)) && (defined(__unix__) || defined(__FreeBSD__))
#define QWEN_ROW_CACHE_HAS_PS5_FLEX_MMAP 1
#include <ps5platform/kernel.h>
#include <sys/mman.h>
#else
#define QWEN_ROW_CACHE_HAS_PS5_FLEX_MMAP 0
#endif

namespace qwen_app {
// Reader-local lifetime seals the source generation. File identities are still
// checked by the reader on every access; no scratch pointer is retained here.
class ImmutableRowCache {
#if defined(QWEN4_NATIVE_TITLE)
    template <unsigned Bytes, unsigned PrimarySets, unsigned FallbackSets, unsigned Ways = 4, unsigned SuperSets = PrimarySets>
    struct SetBank {
        static_assert(SuperSets >= PrimarySets && (SuperSets & (SuperSets - 1)) == 0, "Power-of-two super set count required");
        static_assert(PrimarySets > 0 && (PrimarySets & (PrimarySets - 1)) == 0, "Power-of-two primary set count required");
        static_assert(FallbackSets > 0 && (FallbackSets & (FallbackSets - 1)) == 0, "Power-of-two fallback set count required");
        static_assert(Ways >= 1 && Ways <= 8, "Bounded set associativity required");
        struct Row {
            std::uint64_t offset = 0;
            std::uint64_t tick = 0;
            std::size_t file = 0;
            bool valid = false;
            alignas(16) std::array<unsigned char, Bytes> data{};
        };
        struct Set {
            std::array<Row, Ways> ways{};
        };

#if QWEN_ROW_CACHE_HAS_PS5_FLEX_MMAP
        Set * sets_ptr = nullptr;
        std::size_t active_sets = 0;
        std::size_t mapped_bytes = 0;
        bool heap_fallback = false;
        std::vector<Set> fallback_vec;

        SetBank() = default;
        ~SetBank() {
            if (sets_ptr && mapped_bytes && !heap_fallback) {
                (void)::munmap(sets_ptr, mapped_bytes);
            }
            sets_ptr = nullptr;
            active_sets = 0;
            mapped_bytes = 0;
        }
        SetBank(const SetBank &) = delete;
        SetBank & operator=(const SetBank &) = delete;

        void ensure_allocated() {
            if (sets_ptr) return;
            constexpr std::size_t kFlexReserveFloor = 312ull << 20; // >= 264 MiB OS reserve + 48 MiB safety margin
            std::size_t flex_avail = 0;
            const bool have_flex = (sceKernelAvailableFlexibleMemorySize(&flex_avail) == 0);
            for (const std::size_t cand_sets : { std::size_t(SuperSets), std::size_t(PrimarySets), std::size_t(FallbackSets) }) {
                const std::size_t raw_bytes = cand_sets * sizeof(Set);
                const std::size_t aligned_bytes = (raw_bytes + 16383ull) & ~std::size_t(16383ull);
                if (have_flex && flex_avail >= aligned_bytes + kFlexReserveFloor) {
                    void * p = ::mmap(nullptr, aligned_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                    if (p != MAP_FAILED && p != nullptr) {
                        std::memset(p, 0, aligned_bytes);
                        sets_ptr = static_cast<Set *>(p);
                        active_sets = cand_sets;
                        mapped_bytes = aligned_bytes;
                        heap_fallback = false;
                        return;
                    }
                }
            }
            fallback_vec.resize(FallbackSets);
            sets_ptr = fallback_vec.data();
            active_sets = FallbackSets;
            mapped_bytes = 0;
            heap_fallback = true;
        }
#else
        std::vector<Set> sets_vec;
        Set * sets_ptr = nullptr;
        std::size_t active_sets = 0;

        SetBank() = default;
        void ensure_allocated() {
            if (!sets_ptr) {
                sets_vec.resize(PrimarySets);
                sets_ptr = sets_vec.data();
                active_sets = PrimarySets;
            }
        }
#endif

        static std::size_t index(std::size_t file, std::uint64_t offset, std::size_t set_count) noexcept {
            std::uint64_t h = (offset >> 8) ^ (static_cast<std::uint64_t>(file) * 0x9E3779B97F4A7C15ULL);
            h ^= h >> 30;
            h *= 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 27;
            h *= 0x94D049BB133111EBULL;
            h ^= h >> 31;
            return static_cast<std::size_t>(h & (set_count - 1u));
        }
        bool contains_readonly(std::size_t file, std::uint64_t offset) const noexcept {
            if (!sets_ptr || active_sets == 0) return false;
            const auto & s = sets_ptr[index(file, offset, active_sets)];
            for (const auto & r : s.ways) {
                if (r.valid && r.file == file && r.offset == offset) {
                    return true;
                }
            }
            return false;
        }
        const void * get(std::size_t file, std::uint64_t offset, std::uint64_t tick) noexcept {
            if (!sets_ptr || active_sets == 0) return nullptr;
            auto & s = sets_ptr[index(file, offset, active_sets)];
            for (auto & r : s.ways) {
                if (r.valid && r.file == file && r.offset == offset) {
                    r.tick = tick;
                    return r.data.data();
                }
            }
            return nullptr;
        }
        void put(std::size_t file, std::uint64_t offset, std::size_t bytes, const void * data, std::uint64_t tick) {
            ensure_allocated();
            auto & s = sets_ptr[index(file, offset, active_sets)];
            Row * victim = &s.ways[0];
            for (auto & r : s.ways) {
                if (r.valid && r.file == file && r.offset == offset) {
                    victim = &r;
                    break;
                }
                if (!r.valid) {
                    victim = &r;
                    break;
                }
                if (r.tick < victim->tick) {
                    victim = &r;
                }
            }
            if (bytes < Bytes) {
                std::memset(victim->data.data() + bytes, 0, Bytes - bytes);
            }
            std::memcpy(victim->data.data(), data, bytes);
            victim->file = file;
            victim->offset = offset;
            victim->tick = tick;
            victim->valid = true;
        }
        void clear() noexcept {
            if (!sets_ptr) return;
            for (std::size_t i = 0; i < active_sets; ++i) {
                for (auto & r : sets_ptr[i].ways) {
                    r.valid = false;
                }
            }
        }
    };
    SetBank<320, 16384, 1024, 4, 32768> ple_;
    SetBank<5120, 1024, 128, 4, 1024> embedding_;
#else
    template<unsigned Bytes,unsigned Count>struct Bank {
        struct Row {std::uint64_t offset=0,tick=0;std::size_t file=0;bool valid=false;alignas(16)std::array<unsigned char,Bytes> data{};};
        std::array<Row,Count> rows{};
        const void*get(std::size_t file,std::uint64_t offset,std::uint64_t tick){
            for(auto&r:rows)if(r.valid&&r.file==file&&r.offset==offset){r.tick=tick;return r.data.data();}return nullptr;
        }
        void put(std::size_t file,std::uint64_t offset,const void*data,std::uint64_t tick){
            Row*victim=&rows[0];for(auto&r:rows){if(r.valid&&r.file==file&&r.offset==offset){victim=&r;break;}
                if(!r.valid){victim=&r;break;}if(r.tick<victim->tick)victim=&r;}
            std::memcpy(victim->data.data(),data,Bytes);victim->file=file;victim->offset=offset;victim->tick=tick;victim->valid=true;
        }
        void clear(){for(auto&r:rows)r.valid=false;}
    };
    Bank<320,1024> ple_;Bank<5120,32> embedding_;
#endif
    std::uint64_t tick_=0,hits_=0,misses_=0;
    static constexpr bool is_ple_row(std::size_t bytes) noexcept { return bytes == 256 || bytes == 320; }
    static constexpr bool is_emb_row(std::size_t bytes) noexcept { return bytes == 4096 || bytes == 5120; }
public:
#if defined(QWEN4_NATIVE_TITLE)
    static constexpr std::size_t ple_capacity = 16384ull * 4ull;
    static constexpr std::size_t embedding_capacity = 1024ull * 4ull;
    static constexpr std::size_t payload_bytes = 320ull * ple_capacity + 5120ull * embedding_capacity;
#else
    static constexpr std::size_t ple_capacity = 1024ull;
    static constexpr std::size_t embedding_capacity = 32ull;
    static constexpr std::size_t payload_bytes = 320 * 1024 + 5120 * 32;
#endif
    bool contains_readonly(std::size_t file, std::uint64_t offset, std::size_t bytes) const noexcept {
#if defined(QWEN4_NATIVE_TITLE)
        return is_ple_row(bytes) ? ple_.contains_readonly(file, offset)
             : is_emb_row(bytes) ? embedding_.contains_readonly(file, offset)
             : false;
#else
        (void)file; (void)offset; (void)bytes;
        return false;
#endif
    }
    const void*get(std::size_t file,std::uint64_t offset,std::size_t bytes){
        const void*p=is_ple_row(bytes)?ple_.get(file,offset,++tick_):is_emb_row(bytes)?embedding_.get(file,offset,++tick_):nullptr;
        p?++hits_:++misses_;return p;
    }
    void put(std::size_t file,std::uint64_t offset,std::size_t bytes,const void*data){
        if(!data)throw std::invalid_argument("Completed owned row required");
        if(is_ple_row(bytes)){
#if defined(QWEN4_NATIVE_TITLE)
            ple_.put(file,offset,bytes,data,++tick_);
#else
            Row_copy(ple_,file,offset,bytes,data,++tick_);
#endif
        }else if(is_emb_row(bytes)){
#if defined(QWEN4_NATIVE_TITLE)
            embedding_.put(file,offset,bytes,data,++tick_);
#else
            Row_copy(embedding_,file,offset,bytes,data,++tick_);
#endif
        }else throw std::invalid_argument("Unsupported immutable row size");
    }
#if !defined(QWEN4_NATIVE_TITLE)
private:
    template<class B> static void Row_copy(B&bank,std::size_t file,std::uint64_t offset,std::size_t bytes,const void*data,std::uint64_t tick){
        alignas(16) unsigned char tmp[sizeof(bank.rows[0].data)]{};
        std::memcpy(tmp,data,bytes);
        bank.put(file,offset,tmp,tick);
    }
#endif
public:
    void clear(){ple_.clear();embedding_.clear();tick_=0;}
    std::array<std::uint64_t,2>stats()const{return {hits_,misses_};}
};
}
