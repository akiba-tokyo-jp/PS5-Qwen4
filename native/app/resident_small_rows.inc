// SPDX-License-Identifier: MIT
// Included in ResidentMappedSourceReader's public section. Reuse the original
// scratch leases and workers; all callbacks consume immutable, completed input.
bool upload_small_rows(const std::array<std::uintptr_t,8>&addresses,
        unsigned count,std::size_t bytes,
        const std::function<void(const std::array<SourceReadRequest,12>&,unsigned,
            const std::array<void*,4>&,const std::function<void(unsigned)>&,
            const std::function<void(unsigned,const void*,std::int64_t)>&)>&execute,
        const std::function<void(unsigned,const void*)>&consume,
        std::array<std::uint64_t,5>&counters){
    require_completed_window();
    if(!execute||!consume||!count||count>8||!bytes||bytes>5120)return false;
    std::array<std::size_t,8>files{},order{},group{};
    std::array<const void*,8>cached{};
    std::array<std::uint64_t,8>offset{},begin{},end{};
    for(unsigned i=0;i<count;++i){
        const auto at=addresses[i];
        const auto range=candidate_range([&](const auto&r){return at>=r.at&&at<r.at+r.bytes;});
        if(range==ranges_.end()||bytes>range->bytes-(at-range->at))return false;
        files[i]=range->file;offset[i]=range->offset+at-range->at;
        begin[i]=offset[i]-(offset[i]%model_read_alignment);
        end[i]=begin[i]+rounded(offset[i]-begin[i]+bytes);order[i]=i;
        if(end[i]>files_[files[i]].bytes)return false;
#ifdef QWEN_IMMUTABLE_ROW_CACHE
        if(row_cache_selected_&&(bytes==256||bytes==320||bytes==4096||bytes==5120))cached[i]=row_cache_.get(files[i],offset[i],bytes);
#endif
    }
    std::sort(order.begin(),order.begin()+count,[&](auto a,auto b){
        return files[a]<files[b]||(files[a]==files[b]&&begin[a]<begin[b]);});
    std::array<SourceReadRequest,12>requests{};
    std::array<std::size_t,8>group_file{};
    unsigned groups=0;
    for(unsigned sorted=0;sorted<count;++sorted){
        const unsigned i=unsigned(order[sorted]);
        if(cached[i])continue;
        if(groups&&group_file[groups-1]==files[i]&&
           begin[i]<=requests[groups-1].offset+requests[groups-1].bytes&&
           end[i]-requests[groups-1].offset<=model_read_window/4){
            auto&r=requests[groups-1];r.bytes=std::max<std::uint64_t>(r.offset+r.bytes,end[i])-r.offset;
        }else{
            group_file[groups]=files[i];requests[groups]={-1,nullptr,std::size_t(end[i]-begin[i]),begin[i]};++groups;
        }
        group[i]=groups-1;
    }
#if defined(QWEN4_NATIVE_TITLE)
    if(groups==0){
        std::uint64_t consumer_ns=0;
        {ProfileScope timing(consumer_ns);
         for(unsigned i=0;i<count;++i)consume(i,cached[i]);}
        stats_.consumer_ns+=consumer_ns;
        stats_.bytes+=count*bytes;stats_.chunks+=count;++stats_.parallel_batches;
        ++counters[0];counters[1]+=count;counters[3]+=count*bytes;
        stats_.completed_windows+=count;
        return true;
    }
    for(unsigned i=0;i<groups;++i){
        if(i>0&&group_file[i]==group_file[i-1]){
            requests[i].fd=requests[i-1].fd;
        }else{
            ProfileScope timing(stats_.handle_ns);
            requests[i].fd=handle(group_file[i]);
        }
    }
    if((stats_.parallel_batches&15u)==0u){ProfileScope timing(stats_.headroom_ns);
     if(ops_.system_headroom()<model_read_system_reserve+model_read_flexible_metadata_margin)
         fail("Small-row batch cannot preserve system memory reserves");}
    std::array<void*,4>leases{};
    for(unsigned i=0;i<4;++i)leases[i]=static_cast<unsigned char*>(scratch_)+i*(model_read_window/4);
    busy_=true;pending_windows_=count;
    std::uint64_t consumer_ns=0;unsigned used=0,returned=0;
    try{
        for(unsigned i=0;i<count;++i)if(cached[i]){
            ProfileScope timing(consumer_ns);
            consume(i,cached[i]);++used;
        }
        const auto before=[&](unsigned g){
            if(g>=groups)fail("Small-row batch index out of bounds");
        };
        const auto use=[&](unsigned g,const void*target,std::int64_t got){
            if(g>=groups||got!=std::int64_t(requests[g].bytes))
                fail("Small-row batch returned incomplete input");
            {ProfileScope timing(consumer_ns);
             for(unsigned i=0;i<count;++i)if(!cached[i]&&group[i]==g){
                 const void*row=static_cast<const unsigned char*>(target)+(offset[i]-requests[g].offset);
                 consume(i,row);++used;
#ifdef QWEN_IMMUTABLE_ROW_CACHE
                 if(row_cache_selected_&&(bytes==256||bytes==320||bytes==4096||bytes==5120))row_cache_.put(files[i],offset[i],bytes,row);
#endif
             }}
            ++returned;++stats_.physical_read_calls;stats_.physical_read_bytes+=requests[g].bytes;
            stats_.maximum_chunk=std::max<std::uint64_t>(stats_.maximum_chunk,requests[g].bytes);
            counters[4]+=requests[g].bytes;
        };
        const auto started=ProfileClock::now();const auto hit_consumer_ns=consumer_ns;
        execute(requests,groups,leases,before,use);
        const auto elapsed=profile_elapsed_ns(started);
        const auto miss_consumer_ns=consumer_ns-hit_consumer_ns;
        if(used!=count||returned!=groups)
            fail("Small-row batch completion counters differ");
        stats_.read_ns+=(elapsed>miss_consumer_ns)?(elapsed-miss_consumer_ns):0;
        stats_.consumer_ns+=consumer_ns;
        stats_.bytes+=count*bytes;stats_.chunks+=count;++stats_.parallel_batches;
        ++counters[0];counters[1]+=count;counters[2]+=groups;counters[3]+=count*bytes;
        consumer_started_=ProfileClock::now();completed();return true;
    }catch(...){failed_=true;throw;}
#else
    for(unsigned i=0;i<groups;++i)for(unsigned j=0;j<i;++j)
        if(!source_schedule_parallel(files_[group_file[i]].identity,requests[i].offset,requests[i].bytes,
            files_[group_file[j]].identity,requests[j].offset,requests[j].bytes))return false;
    // At most eight original files: acquiring all descriptors cannot evict a
    // request's handle from the original bounded eight-entry descriptor cache.
    for(unsigned i=0;i<groups;++i){ProfileScope timing(stats_.handle_ns);requests[i].fd=handle(group_file[i]);}
    std::array<void*,4>leases{};
    for(unsigned i=0;i<4;++i)leases[i]=static_cast<unsigned char*>(scratch_)+i*(model_read_window/4);
    busy_=true;pending_windows_=count;
    std::uint64_t consumer_ns=0,metadata_ns=0;unsigned used=0,returned=0;
    try{
        // A hit is consumed while all source identities are still checked and
        // before a later miss can replace an owned cache row.
        for(unsigned i=0;i<count;++i)if(cached[i]){
            {ProfileScope timing(metadata_ns);const auto fd=handle(files[i]);
             if(ops_.system_headroom()<model_read_system_reserve+model_read_flexible_metadata_margin||
                ops_.identity(fd)!=files_[files[i]].identity)fail("Cached row source identity or reserves changed");}
            {ProfileScope timing(consumer_ns);consume(i,cached[i]);++used;}
            {ProfileScope timing(metadata_ns);if(ops_.identity(handle(files[i]))!=files_[files[i]].identity)
                fail("Cached row source identity changed after consumption");}
        }
        const auto before=[&](unsigned g){ProfileScope timing(metadata_ns);
            if(g>=groups||ops_.system_headroom()<model_read_system_reserve+model_read_flexible_metadata_margin||
               ops_.identity(requests[g].fd)!=files_[group_file[g]].identity)
                fail("Small-row batch cannot preserve original source identity and reserves");};
        const auto use=[&](unsigned g,const void*target,std::int64_t got){
            {ProfileScope timing(metadata_ns);
             if(g>=groups||got!=std::int64_t(requests[g].bytes)||
                ops_.identity(requests[g].fd)!=files_[group_file[g]].identity)
                fail("Small-row batch returned incomplete or changed input");}
            {ProfileScope timing(consumer_ns);
             for(unsigned i=0;i<count;++i)if(!cached[i]&&group[i]==g){
                 const void*row=static_cast<const unsigned char*>(target)+(offset[i]-requests[g].offset);
                 consume(i,row);++used;
#ifdef QWEN_IMMUTABLE_ROW_CACHE
                 if(row_cache_selected_&&(bytes==256||bytes==320||bytes==4096||bytes==5120))row_cache_.put(files[i],offset[i],bytes,row);
#endif
             }}
            ++returned;++stats_.physical_read_calls;stats_.physical_read_bytes+=requests[g].bytes;
            stats_.maximum_chunk=std::max<std::uint64_t>(stats_.maximum_chunk,requests[g].bytes);
            counters[4]+=requests[g].bytes;
        };
        const auto started=ProfileClock::now();const auto hit_consumer_ns=consumer_ns,hit_metadata_ns=metadata_ns;
        if(groups)execute(requests,groups,leases,before,use);
        const auto elapsed=profile_elapsed_ns(started);
        const auto miss_consumer_ns=consumer_ns-hit_consumer_ns,miss_metadata_ns=metadata_ns-hit_metadata_ns;
        if(used!=count||returned!=groups||miss_consumer_ns>elapsed||miss_metadata_ns>elapsed-miss_consumer_ns)
            fail("Small-row batch completion counters differ");
        stats_.read_ns+=elapsed-miss_consumer_ns-miss_metadata_ns;stats_.consumer_ns+=consumer_ns;
        stats_.bytes+=count*bytes;stats_.chunks+=count;++stats_.parallel_batches;
        ++counters[0];counters[1]+=count;counters[2]+=groups;counters[3]+=count*bytes;
        consumer_started_=ProfileClock::now();completed();return true;
    }catch(...){failed_=true;throw;}
#endif
}

#if defined(QWEN4_NATIVE_TITLE)
bool prewarm_small_rows_wide(
        std::uintptr_t base_at,
        const std::int32_t * row_indices,
        std::size_t n_indices,
        std::size_t bytes,
        std::size_t row_stride,
        const std::function<void(const std::array<SourceReadRequest,12>&,unsigned,
            const std::array<void*,4>&,const std::function<void(unsigned)>&,
            const std::function<void(unsigned,const void*,std::int64_t)>&)>&execute,
        std::array<std::uint64_t,5>&counters){
    require_completed_window();
    if(!row_cache_selected_||!execute||!row_indices||n_indices<=32||n_indices>8192||
       !(bytes==256||bytes==320||bytes==4096||bytes==5120)||row_stride<bytes)return false;
    const auto first_it=candidate_range([&](const auto&r){return base_at>=r.at&&base_at<r.at+r.bytes;});
    if(first_it==ranges_.cend())return false;
    const std::size_t first_idx=static_cast<std::size_t>(first_it-ranges_.cbegin());
    const std::size_t ple_owner=first_it->owner;

    struct PendingRow {
        std::size_t file;
        std::uint64_t off;
        std::uint64_t begin;
        std::uint64_t end;
    };
    std::vector<PendingRow> miss_rows;
    miss_rows.reserve(n_indices);
    for(std::size_t k=0;k<n_indices;++k){
        const std::int32_t ridx=row_indices[k];
        if(ridx<0)continue;
        const std::uint64_t rel=static_cast<std::uint64_t>(ridx)*row_stride;
        if(rel>std::numeric_limits<std::uintptr_t>::max()-base_at)continue;
        const std::uintptr_t row_at=base_at+static_cast<std::uintptr_t>(rel);
        const Range*rp=nullptr;
        if(row_at>=first_it->at){
            const std::size_t est_idx=first_idx+static_cast<std::size_t>((row_at-first_it->at)>>29);
            if(est_idx<ranges_.size()){
                const auto&cand=ranges_[est_idx];
                if(cand.owner==ple_owner&&row_at>=cand.at&&row_at<cand.at+cand.bytes){
                    rp=&cand;
                }
            }
        }
        if(!rp){
            const auto it=candidate_range([&](const auto&r){
                return r.owner==ple_owner&&row_at>=r.at&&row_at<r.at+r.bytes;
            });
            if(it!=ranges_.cend())rp=&(*it);
        }
        if(!rp||bytes>rp->bytes-(row_at-rp->at))continue;
        const std::size_t file=rp->file;
        const std::uint64_t file_bytes=files_[file].bytes;
        const std::uint64_t off=rp->offset+(row_at-rp->at);
        if(row_cache_.contains_readonly(file,off,bytes))continue;
        const std::uint64_t bg=off-(off%model_read_alignment);
        const std::uint64_t ed=bg+rounded(off-bg+bytes);
        if(ed>file_bytes)continue;
        miss_rows.push_back({file,off,bg,ed});
    }
    if(miss_rows.empty())return true;

    std::sort(miss_rows.begin(),miss_rows.end(),[](const PendingRow&a,const PendingRow&b){
        return (a.file!=b.file)?(a.file<b.file):(a.off<b.off);
    });
    miss_rows.erase(
        std::unique(miss_rows.begin(),miss_rows.end(),[](const PendingRow&a,const PendingRow&b){
            return a.file==b.file&&a.off==b.off;
        }),
        miss_rows.end());

    {ProfileScope timing(stats_.headroom_ns);
     if(ops_.system_headroom()<model_read_system_reserve+model_read_flexible_metadata_margin)
         fail("Wide small-row prewarm cannot preserve system memory reserves");}

    std::array<void*,4>leases{};
    for(unsigned i=0;i<4;++i)leases[i]=static_cast<unsigned char*>(scratch_)+i*(model_read_window/4);

    // Zero empty-page gap amplification: coalesce only rows sharing the same or contiguous 16 KiB page within the same 512 MiB shard!
    constexpr std::uint64_t kMaxSpan = model_read_window / 4;
    std::size_t last_file=SIZE_MAX;
    int last_fd=-1;
    std::size_t cursor=0;
    while(cursor<miss_rows.size()){
        std::array<SourceReadRequest,12>requests{};
        std::array<std::pair<std::size_t,std::size_t>,12>grp_slice{};
        unsigned groups=0;
        while(cursor<miss_rows.size()&&groups<12u){
            const std::size_t g_file=miss_rows[cursor].file;
            if(g_file!=last_file){
                ProfileScope timing(stats_.handle_ns);
                last_fd=handle(g_file);
                last_file=g_file;
            }
            const std::size_t g_start=cursor;
            std::uint64_t g_begin=miss_rows[cursor].begin;
            std::uint64_t g_end=miss_rows[cursor].end;
            ++cursor;
            while(cursor<miss_rows.size()&&miss_rows[cursor].file==g_file){
                const auto&nx=miss_rows[cursor];
                const std::uint64_t cand_end=std::max(g_end,nx.end);
                if(nx.begin<=g_end&&(cand_end-g_begin)<=kMaxSpan){
                    g_end=cand_end;
                    ++cursor;
                }else{
                    break;
                }
            }
            requests[groups]={last_fd,nullptr,static_cast<std::size_t>(g_end-g_begin),g_begin};
            grp_slice[groups]={g_start,cursor};
            ++groups;
        }
        const std::size_t wave_rows=grp_slice[groups-1u].second-grp_slice[0].first;
        busy_=true;pending_windows_=wave_rows;
        std::uint64_t consumer_ns=0;unsigned used=0,returned=0;
        try{
            const auto before=[&](unsigned g){
                if(g>=groups)fail("Wide small-row prewarm group out of bounds");
            };
            const auto use=[&](unsigned g,const void*target,std::int64_t got){
                if(g>=groups||got!=std::int64_t(requests[g].bytes))
                    fail("Wide small-row prewarm returned incomplete input");
                {ProfileScope timing(consumer_ns);
                 for(std::size_t ri=grp_slice[g].first;ri<grp_slice[g].second;++ri){
                     const void*row=static_cast<const unsigned char*>(target)+(miss_rows[ri].off-requests[g].offset);
                     row_cache_.put(miss_rows[ri].file,miss_rows[ri].off,bytes,row);
                     ++used;
                 }}
                ++returned;++stats_.physical_read_calls;stats_.physical_read_bytes+=requests[g].bytes;
                stats_.maximum_chunk=std::max<std::uint64_t>(stats_.maximum_chunk,requests[g].bytes);
                counters[4]+=requests[g].bytes;
            };
            const auto started=ProfileClock::now();
            execute(requests,groups,leases,before,use);
            const auto elapsed=profile_elapsed_ns(started);
            if(used!=wave_rows||returned!=groups)
                fail("Wide small-row prewarm completion counters differ");
            stats_.read_ns+=(elapsed>consumer_ns)?(elapsed-consumer_ns):0;
            stats_.consumer_ns+=consumer_ns;
            counters[2]+=groups;
            consumer_started_=ProfileClock::now();completed();
        }catch(...){failed_=true;throw;}
    }
    return true;
}
#endif
