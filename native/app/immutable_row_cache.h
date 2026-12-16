// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace qwen_app {
// Reader-local lifetime seals the source generation. File identities are still
// checked by the reader on every access; no scratch pointer is retained here.
class ImmutableRowCache {
#if defined(QWEN4_NATIVE_TITLE)
    template <unsigned Bytes, unsigned Sets, unsigned Ways = 4>
    struct SetBank {
        static_assert(Sets > 0 && (Sets & (Sets - 1)) == 0, "Power-of-two set count required");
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
        std::vector<Set> sets;
        SetBank() = default;
        void ensure_allocated() {
            if (sets.empty()) {
                sets.resize(Sets);
            }
        }
        static std::size_t index(std::size_t file, std::uint64_t offset) noexcept {
            std::uint64_t h = (offset >> 8) ^ (static_cast<std::uint64_t>(file) * 0x9E3779B97F4A7C15ULL);
            h ^= h >> 30;
            h *= 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 27;
            h *= 0x94D049BB133111EBULL;
            h ^= h >> 31;
            return static_cast<std::size_t>(h & (Sets - 1));
        }
        const void * get(std::size_t file, std::uint64_t offset, std::uint64_t tick) noexcept {
            if (sets.empty()) return nullptr;
            auto & s = sets[index(file, offset)];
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
            auto & s = sets[index(file, offset)];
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
            for (auto & s : sets) {
                for (auto & r : s.ways) {
                    r.valid = false;
                }
            }
        }
    };
    SetBank<320, 1024, 4> ple_;
    SetBank<5120, 128, 4> embedding_;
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
    static constexpr std::size_t ple_capacity = 1024ull * 4ull;
    static constexpr std::size_t embedding_capacity = 128ull * 4ull;
    static constexpr std::size_t payload_bytes = 320ull * ple_capacity + 5120ull * embedding_capacity;
#else
    static constexpr std::size_t ple_capacity = 1024ull;
    static constexpr std::size_t embedding_capacity = 32ull;
    static constexpr std::size_t payload_bytes = 320 * 1024 + 5120 * 32;
#endif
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
