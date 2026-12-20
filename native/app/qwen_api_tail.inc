// SPDX-License-Identifier: MIT
        // === PS5 Qwen OpenAI-Compatible API Server (Persistent Cache & Multi-Slot Turn-End Prefix Reuse) ===
        const auto * chat_template_ptr = llama_model_chat_template(model, nullptr);
        if (!chat_template_ptr || !*chat_template_ptr) {
            throw std::runtime_error("Original chat template required");
        }
        const std::string chat_template_str(chat_template_ptr);
        qwen_native_driver_complete();
        resident_sample("original_model_context_completed");
        qwen_native_stage("openai_api_model_ready");

#if defined(QWEN4_NATIVE_TITLE)
        std::string api_model_id = "qwen4-35b-a3b";
        std::string api_bind = "0.0.0.0";
        int api_port = startup.port > 0 ? startup.port : 8087;
        const std::string qwen_default_runtime_dir = "/app0/qwen4-runtime";
#else
        std::string api_model_id = "qwen3.8-flash-next";
        std::string api_bind = "0.0.0.0";
        int api_port = startup.port > 0 ? startup.port : 8086;
        const std::string qwen_default_runtime_dir = "/app0/qwen-runtime";
#endif
        bool qwen_p3_ssd_prefix_enabled = true;
        bool qwen_p4_prewarm_enabled = true;
        bool qwen4_mtp_speculative_enabled = true;
        std::string qwen4_custom_bundles_dir;
        const std::string qwen_active_runtime_dir =
            qwen_runtime_dir.empty() ? qwen_default_runtime_dir : qwen_runtime_dir;
        const std::string qwen_p3_ssd_prefix_dir = qwen_active_runtime_dir + "/prefix-cache";
        const std::string qwen_p4_residency_path = qwen_active_runtime_dir + "/moe-residency.bin";
        const std::string qwen_p4_coact_path = qwen_active_runtime_dir + "/moe-coact.bin";
        try {
            std::ifstream app_cfg(cfg_arg);
            if (app_cfg) {
                auto cfg_j = Json::parse(app_cfg);
                if (cfg_j.contains("model_id") && cfg_j.at("model_id").is_string()) {
                    api_model_id = cfg_j.at("model_id").get<std::string>();
                }
                if (cfg_j.contains("bind_address") && cfg_j.at("bind_address").is_string()) {
                    api_bind = cfg_j.at("bind_address").get<std::string>();
                }
                if (cfg_j.contains("prefix_cache_ssd_enabled") && cfg_j.at("prefix_cache_ssd_enabled").is_boolean()) {
                    qwen_p3_ssd_prefix_enabled = cfg_j.at("prefix_cache_ssd_enabled").get<bool>();
                }
                if (cfg_j.contains("expert_cache_prewarm_enabled") && cfg_j.at("expert_cache_prewarm_enabled").is_boolean()) {
                    qwen_p4_prewarm_enabled = cfg_j.at("expert_cache_prewarm_enabled").get<bool>();
                }
                if (cfg_j.contains("expert_bundles_dir") && cfg_j.at("expert_bundles_dir").is_string()) {
                    qwen4_custom_bundles_dir = cfg_j.at("expert_bundles_dir").get<std::string>();
                }
                if (cfg_j.contains("mtp_speculative_enabled") && cfg_j.at("mtp_speculative_enabled").is_boolean()) {
                    qwen4_mtp_speculative_enabled = cfg_j.at("mtp_speculative_enabled").get<bool>();
                }
            }
        } catch (...) {}

#if defined(QWEN4_NATIVE_TITLE)
        struct Qwen4DirectBundleFdOwner {
            std::array<int, 41> fds;
            std::array<int, 41> shadow_fds;
            std::uint32_t opened_count = 0;
            std::uint32_t shadow_opened_count = 0;
            Qwen4DirectBundleFdOwner() noexcept {
                fds.fill(-1);
                shadow_fds.fill(-1);
            }
            ~Qwen4DirectBundleFdOwner() {
                for (unsigned il = 0; il < 41u; ++il) {
                    if (shadow_fds[il] >= 0) {
                        qwen_register_shadow_bundle_fd(il, -1);
                        (void)close(shadow_fds[il]);
                        shadow_fds[il] = -1;
                    }
                    if (fds[il] >= 0) {
                        (void)close(fds[il]);
                        fds[il] = -1;
                    }
                }
            }
            void open_from_candidates(const std::vector<std::string> & dirs) noexcept {
                for (const auto & dir : dirs) {
                    if (dir.empty()) continue;
                    std::uint32_t got = 0;
                    std::uint32_t sgot = 0;
                    for (unsigned il = 0; il < 41u; ++il) {
                        char rel[32];
                        std::snprintf(rel, sizeof(rel), "/part-%03u.bin", il);
                        const std::string p = dir + rel;
                        if (fds[il] >= 0) {
                            ++got;
                        } else {
                            int fd = open(p.c_str(), O_RDONLY | O_DIRECT);
                            if (fd >= 0) {
                                fds[il] = fd;
                                ++got;
                            }
                        }
                        if (fds[il] >= 0) {
                            if (shadow_fds[il] >= 0) {
                                ++sgot;
                            } else {
                                int sfd = open(p.c_str(), O_RDONLY | O_DIRECT);
                                if (sfd >= 0) {
                                    shadow_fds[il] = sfd;
                                    qwen_register_shadow_bundle_fd(il, sfd);
                                    ++sgot;
                                }
                            }
                        }
                    }
                    if (got > opened_count) opened_count = got;
                    if (sgot > shadow_opened_count) shadow_opened_count = sgot;
                    if (opened_count >= 40u) break;
                }
            }
        } qwen4_bundle_fds;
        {
            std::vector<std::string> bundle_candidates;
            if (!qwen4_custom_bundles_dir.empty()) bundle_candidates.push_back(qwen4_custom_bundles_dir);
            bundle_candidates.push_back(model_directory + "/expert-bundles");
            bundle_candidates.push_back(model_directory + "/qwen4-expert-bundles");
            bundle_candidates.push_back(qwen_active_runtime_dir + "/expert-bundles");
            bundle_candidates.push_back(qwen_active_runtime_dir + "/qwen4-expert-bundles");
            qwen4_bundle_fds.open_from_candidates(bundle_candidates);
        }
#endif

        const std::uint32_t n_ctx_live = llama_n_ctx(context);
        std::uint64_t req_ordinal = 0;
        bool engine_initialized = false;
        bool first_request_pending = true;
        qwen_app::PrefixCacheHelper prefix_cache;
        qwen_api_opt::MtpSpeculativeDecoder mtp_decoder;
#if defined(QWEN4_NATIVE_TITLE)
        prefix_cache.configure_ssd_store(
            qwen_p3_ssd_prefix_dir, qwen_p3_ssd_prefix_enabled, n_ctx_live, configured_prefill_tokens, false, qwen4_kv_q8_0, qwen4_multi_slot_32k);
#else
        prefix_cache.configure_ssd_store(
            qwen_p3_ssd_prefix_dir, qwen_p3_ssd_prefix_enabled, n_ctx_live, configured_prefill_tokens, false);
#endif

        {
            qwen_app_select_Q2_reader(1);
#if defined(QWEN4_NATIVE_TITLE)
            qwen_app_select_Q2_bundle(false);
            qwen_app_select_Q2_normal_IO(0);
#else
            qwen_app_select_Q2_bundle(true);
            qwen_app_select_Q2_normal_IO(5);
            qwen_app_select_current_bundle(true);
            qwen_app_io_trial_select(true);
#endif
            qwen_app_complete_predictive_expert();

            qwen_native_driver_begin();
            engine.reset();
            qwen_native_driver_complete();
            qwen_app_configure_predictive_cache(false);

            qwen_native_driver_begin();
            qwen_app_select_Q2_probation(true);
            qwen_app_select_Q2_temporal(0);
            if (qwen_app_small_rows_select) qwen_app_small_rows_select(true);
            qwen_app_row_cache_select(true, true);
            qwen_app_protection_begin(true, true);
#if defined(QWEN4_NATIVE_TITLE)
            qwen_app_select_output_Q8_slots(qwen_app_moe_actual_slots ? qwen_app_moe_actual_slots() : 3456u);
#else
            qwen_app_select_output_Q8_slots(qwen_app_moe_actual_slots ? qwen_app_moe_actual_slots() : 3712u);
#endif
            llama_memory_clear(llama_get_memory(context), true);
            qwen_resident_cache_reset_stats reset_st{};
            qwen_app_reset_resident_expert_cache(&reset_st);
#if defined(QWEN4_NATIVE_TITLE)
            qwen_app_route_begin(5u);
#else
            qwen_app_route_begin(14);
#endif
            engine = std::make_unique<qwen_app::LlamaEngine>(model, context, prefill_tokens);
            qwen_app::PrefixCacheHelper::set_engine_prefill_tokens(
                *engine, std::max<std::uint32_t>(configured_prefill_tokens, 256u));
            // Omit per-token stage observer and coalesce driver idle/epoch-retire/journal-fsync boundaries
            // to once per HTTP request while preserving immediate fault retention on any inference exception.
            constexpr auto noop_gpu_boundary = +[]() noexcept {};
            engine->set_gpu_boundaries(noop_gpu_boundary, noop_gpu_boundary,
                                       qwen_native_driver_retain, nullptr);
            if (qwen_p4_prewarm_enabled && qwen_app_moe_prewarm_residency) {
                (void)qwen_app_moe_prewarm_residency(qwen_p4_residency_path.c_str());
            }
#if defined(QWEN4_NATIVE_TITLE)
            if (qwen_p4_prewarm_enabled && qwen_shadow_load_coact) {
                (void)qwen_shadow_load_coact(qwen_p4_coact_path.c_str());
            }
#endif
            if (qwen_vk_prewarm_persistent_descriptors) {
                qwen_vk_prewarm_persistent_descriptors();
            }
#if defined(QWEN4_NATIVE_TITLE)
            if (mtp_decoder.init(model, context, configured_n_ctx, configured_prefill_tokens, qwen4_mtp_speculative_enabled, qwen4_kv_q8_0)) {
                prefix_cache.bind_mtp(&mtp_decoder);
            }
#endif
            qwen_api_opt::enable_single_submit_decode_tail();
            qwen_native_driver_complete();
            qwen_app::configure_native_six_bank_refill(false);
            engine_initialized = true;
        }
        const double qwen_d2_startup_to_ready_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - qwen_d2_t_main_entry).count();

        auto build_runtime_status_unlocked = [&]() -> Json {
            Json ex = {
                {"requests_served", req_ordinal},
                {"n_ctx", n_ctx_live},
                {"arm", QWEN_API_ARM_NAME},
                {"configured_prefill_tokens", configured_prefill_tokens},
                {"llama_n_batch", llama_n_batch(context)},
                {"llama_n_ubatch", llama_n_ubatch(context)}
            };
#if defined(QWEN4_NATIVE_TITLE)
            ex["title_id"] = "PPSA99194";
            ex["kv_type"] = qwen4_kv_q8_0 ? "q8_0" : "f16";
            ex["moe_residency_magic"] = "Q4MOER01";
            ex["prefix_ssd_magic"] = "Q4PXSSD1";
            ex["qwen4_bundle_parts_opened"] = qwen4_bundle_fds.opened_count;
            ex["qwen4_shadow_bundle_parts_opened"] = qwen4_bundle_fds.shadow_opened_count;
            ex["prefix_multi_slot_32k"] = qwen4_multi_slot_32k;
#endif
            ex["prefix_cache"] = {
                {"exact_hits", prefix_cache.stats.exact_hits},
                {"partial_hits", prefix_cache.stats.partial_hits},
                {"misses", prefix_cache.stats.misses},
                {"captures", prefix_cache.stats.captures},
                {"turn_end_captures", prefix_cache.stats.turn_end_captures},
                {"turn_end_hits", prefix_cache.stats.turn_end_hits},
                {"total_reused_tokens", prefix_cache.stats.total_reused_tokens},
                {"last_reused_tokens", prefix_cache.stats.last_reused_tokens},
                {"last_hit_kind", prefix_cache.stats.last_hit_kind},
                {"last_restore_ms", prefix_cache.stats.last_restore_ms},
                {"last_capture_ms", prefix_cache.stats.last_capture_ms},
                {"ssd_enabled", prefix_cache.ssd_enabled_},
                {"ssd_hits", prefix_cache.stats.ssd_hits},
                {"ssd_saves", prefix_cache.stats.ssd_saves},
                {"ssd_indexed_entries", prefix_cache.stats.ssd_indexed_entries},
                {"last_ssd_load_ms", prefix_cache.stats.last_ssd_load_ms},
                {"last_ssd_save_ms", prefix_cache.stats.last_ssd_save_ms},
                {"slot_count_valid", prefix_cache.valid_slot_count()},
                {"prefix_slot_tokens", prefix_cache.latest_slot_tokens_of_kind(1)},
                {"full_slot_tokens", prefix_cache.latest_slot_tokens_of_kind(2)},
                {"turn_slot_tokens", prefix_cache.latest_slot_tokens_of_kind(3)},
                {"direct_mapped_bytes", prefix_cache.direct_mapped_bytes()},
                {"flexible_mapped_bytes", 0u},
                {"available_direct_bytes", qwen_api_opt::query_available_direct_bytes()},
                {"available_flexible_bytes", qwen_api_opt::query_available_flexible_bytes()}
            };
            {
                std::uint64_t gdnc[3]{};
                if (qwen_gdn_fused_stats) {
                    qwen_gdn_fused_stats(gdnc);
                }
                ex["gdn_wave64_fusion"] = {
                    {"gdn_gates_dispatches", gdnc[0]},
                    {"gdn_inplace_dispatches", gdnc[1]},
                    {"rms_norm_gated128_dispatches", gdnc[2]},
                    {"gdn_conv_silu_l2_dec1_dispatches", (qwen_gdn_conv_l2_stats ? ([&](){ std::uint64_t c2[2]{}; qwen_gdn_conv_l2_stats(c2); return c2[0]; })() : 0ull)},
                    {"gdn_conv_silu_l2_batch_dispatches", (qwen_gdn_conv_l2_stats ? ([&](){ std::uint64_t c2[2]{}; qwen_gdn_conv_l2_stats(c2); return c2[1]; })() : 0ull)},
                    {"gpu_argmax_margin_dispatches", (qwen_argmax_margin_dispatch_count ? qwen_argmax_margin_dispatch_count() : 0ull)},
                    {"mtp_shortlist_dispatches", (qwen_mtp_shortlist_dispatch_count ? qwen_mtp_shortlist_dispatch_count() : 0ull)}
                };
            }
            ex["vk_prefill_pipeline"] = {
                {"bound", qwen_app::g_vk_serialize_submissions_ptr.load(std::memory_order_relaxed) != nullptr},
                {"pipelined_batches", qwen_app::g_vk_prefill_pipelined_batches.load(std::memory_order_relaxed)},
                {"decode_async_overlap", true}
            };
            {
                std::uint64_t dc_en = 0, dc_hits = 0, dc_misses = 0, dc_pq = 0, dc_pd = 0;
                char dc_scoped[33] = {0};
                if (radv_ps5_disk_cache_get_stats) {
                    radv_ps5_disk_cache_get_stats(&dc_en, &dc_hits, &dc_misses, &dc_pq, &dc_pd, dc_scoped);
                }
                ex["shader_cache"] = {
                    {"configured_enabled", qwen_d2_shader_cache_enabled},
                    {"profile_cache_id", qwen_d2_profile_cache_id},
                    {"scoped_driver_id", std::string(dc_scoped)},
                    {"cache_dir", qwen_d2_shader_cache_dir},
                    {"enabled_instances", dc_en},
                    {"hits", dc_hits},
                    {"misses", dc_misses},
                    {"puts_queued", dc_pq},
                    {"puts_done", dc_pd}
                };
                ex["startup_timings"] = {
                    {"backend_init_ms", qwen_d2_backend_init_ms},
                    {"model_load_ms", qwen_d2_model_load_ms},
                    {"context_init_ms", qwen_d2_context_init_ms},
                    {"startup_to_ready_ms", qwen_d2_startup_to_ready_ms}
                };
            }
            {
                std::uint64_t ps5_sh[30]{};
                if (qwen_ps5_shader_counts) {
                    qwen_ps5_shader_counts(ps5_sh, 30);
                }
                std::uint64_t ps5_sh_total = 0;
                for (auto v : ps5_sh) ps5_sh_total += v;
                ex["ps5_compute_shaders"] = {
                    {"matmul_id_quant_f32_f16acc", ps5_sh[2]},
                    {"mul_mat_vec_q8_0_f32_f32_subgroup_no_shmem", ps5_sh[10]},
                    {"topk_moe_f32", ps5_sh[13]},
                    {"rms_norm_f32", ps5_sh[14]},
                    {"rms_norm_mul_add_f32", ps5_sh[15]},
                    {"l2_norm_f32", ps5_sh[16]},
                    {"sum_rows_f32", ps5_sh[17]},
                    {"mul_mat_vec_q8_0_f32_f32_subgroup", ps5_sh[18]},
                    {"mul_mat_vec_q4_0_f32_f32_subgroup_no_shmem", ps5_sh[19]},
                    {"mul_mat_vec_q4_0_f32_f32_subgroup", ps5_sh[20]},
                    {"mul_mat_vec_id_q2_0_f32_f32_subgroup_no_shmem", ps5_sh[21]},
                    {"mul_mat_vec_id_q2_k_f32_f32_subgroup_no_shmem", ps5_sh[22]},
                    {"mul_mat_vec_f32_f32_f32_subgroup_no_shmem", ps5_sh[23]},
                    {"mul_mat_vec_f32_f32_f32_subgroup", ps5_sh[24]},
                    {"mul_mat_vec_id_q4_0_f32_f32_subgroup_no_shmem", ps5_sh[25]},
                    {"mul_mat_vec_id_q4_0_f32_f32_subgroup", ps5_sh[26]},
                    {"mul_mat_vec_id_q8_0_f32_f32_subgroup", ps5_sh[27]},
                    {"mul_mat_vec_id_q2_0_f32_f32_subgroup", ps5_sh[28]},
                    {"mul_mat_vec_id_q2_k_f32_f32_subgroup", ps5_sh[29]},
                    {"total_preparations", ps5_sh_total}
                };
            }
            {
                std::uint64_t ps[22]{};
                if (qwen_post_submit_stats) {
                    qwen_post_submit_stats(ps);
                }
                ex["m2b_fused_rank"] = {
                    {"fused_router_graph_layers", qwen_m2b_fused_router_layer_count ? qwen_m2b_fused_router_layer_count() : 0u},
                    {"gpu_cache_rank_dispatches", qwen_gpu_cache_rank_dispatch_count ? qwen_gpu_cache_rank_dispatch_count() : 0u},
                    {"flops_cap_resets", qwen_vk_flops_cap_reset_count ? qwen_vk_flops_cap_reset_count() : 0u},
                    {"vk_graph_calls", ps[0] + ps[1]},
                    {"vk_flop_splits", ps[6] + ps[7]},
                    {"vk_node_cap_splits", ps[8] + ps[9]},
                    {"vk_submit_batches", ps[10] + ps[11]},
                    {"vk_max_batch_nodes", std::max(ps[12], ps[13])},
                    {"vk_sync_calls", ps[20] + ps[21]}
                };
            }
            {
                std::uint64_t uf_calls = 0, uf_bytes = 0, ufb_calls = 0;
                if (qwen_uma_read_stats) {
                    qwen_uma_read_stats(&uf_calls, &uf_bytes, &ufb_calls);
                }
                ex["m2a_uma_sync"] = {
                    {"fast_uma_reads", uf_calls},
                    {"fast_uma_bytes", uf_bytes},
                    {"fallback_staged_reads", ufb_calls},
                    {"slot_map_uploads", qwen_app::scheduler_slot_map_counts[1]},
                    {"slot_map_reuses", qwen_app::scheduler_slot_map_counts[2]}
                };
            }
            {
                std::uint64_t ple_precast = 0, ple_joined = 0;
                qwen_ple_fusion_stats(&ple_precast, &ple_joined);
                std::uint64_t rc_st[2]{};
                std::uint64_t sr_st[5]{};
                if (qwen_app_row_cache_stats) qwen_app_row_cache_stats(rc_st);
                if (qwen_app_small_rows_stats) qwen_app_small_rows_stats(sr_st);
                ex["ple_fusion"] = {
                    {"precast_graph_hits", ple_precast},
                    {"joined_kv_graph_hits", ple_joined},
                    {"row_cache_hits", rc_st[0]},
                    {"row_cache_misses", rc_st[1]},
                    {"small_row_batches", sr_st[0]},
                    {"small_row_logical_rows", sr_st[1]},
                    {"small_row_physical_groups", sr_st[2]}
                };
            }
            {
                std::uint32_t act_s = 0, occ_s = 0, pw_s = 0, pw_prim = 0, pw_part = 0;
                double pw_ms = 0.0;
                std::uint64_t pw_saves = 0;
                if (qwen_app_moe_prewarm_stats) {
                    qwen_app_moe_prewarm_stats(&act_s, &occ_s, &pw_s, &pw_prim, &pw_part, &pw_ms, &pw_saves);
                }
                ex["moe_prewarm"] = {
                    {"active_slots", act_s},
                    {"occupied_slots", occ_s},
                    {"prewarm_enabled", qwen_p4_prewarm_enabled},
                    {"prewarmed_slots", pw_s},
                    {"prewarmed_primary_slots", pw_prim},
                    {"prewarmed_part_preadv_slots", pw_part},
                    {"prewarm_ms", pw_ms},
                    {"residency_saves", pw_saves},
                    {"topic_handoff_prewarmed", (qwen_app_moe_topic_handoff_count ? qwen_app_moe_topic_handoff_count() : 0ull)}
                };
            }
            {
                QwenDirectBundleIoStats dios{};
                qwen_direct_bundle_io_stats(&dios);
                ex["direct_bundle_io"] = {
                    {"batches", dios.batches},
                    {"preadv_zero_copy_bundles", dios.preadv_zero_copy_bundles},
                    {"worker_parallel_bundles", dios.worker_parallel_bundles},
                    {"fallback_bundles", dios.fallback_bundles},
                    {"first_preadv_errno", dios.first_preadv_errno},
                    {"captured_fds", dios.captured_fds},
                    {"has_shared_window", dios.has_shared_window},
                    {"bank_ptrs_verified", dios.bank_ptrs_verified},
                    {"shadow_prefetch_submitted", dios.shadow_prefetch_submitted},
                    {"shadow_prefetch_hits", dios.shadow_prefetch_hits},
                    {"prefill_prefetch_submitted", dios.prefill_prefetch_submitted},
                    {"prefill_prefetch_hits", dios.prefill_prefetch_hits},
                    {"shadow_ring_flex_backed", dios.shadow_ring_flex_backed}
                };
            }
            {
                std::uint64_t vkd[4]{};
                if (qwen_vk_desc_cache_stats) {
                    qwen_vk_desc_cache_stats(vkd);
                }
                ex["vk_desc_cache"] = {
                    {"prefill_batches", vkd[0]},
                    {"decode_passes", vkd[1]},
                    {"prewarmed_sets", vkd[2]},
                    {"preserved_cleanups", vkd[3]}
                };
            }
            {
                std::uint64_t cont_st[5]{};
                if (qwen_vk_continuous_decode_stats) {
                    qwen_vk_continuous_decode_stats(cont_st);
                }
                ex["gpu_continuous_decode"] = {
                    {"all_hit_windows", cont_st[0]},
                    {"elided_layer_syncs", cont_st[1]},
                    {"window_replays", cont_st[2]},
                    {"zero_replay_rescues", (qwen_vk_continuous_zero_replay_count ? qwen_vk_continuous_zero_replay_count() : 0ull)},
                    {"ext_ckpt_reuses", (qwen_vk_continuous_ext_ckpt_reuse_count ? qwen_vk_continuous_ext_ckpt_reuse_count() : 0ull)},
                    {"single_splits", cont_st[3]},
                    {"window_width", cont_st[4]}
                };
            }
            {
                const double mtp_acc_rate = mtp_decoder.stats_.drafts > 0
                    ? (double(mtp_decoder.stats_.accepted) / double(mtp_decoder.stats_.drafts))
                    : 0.0;
                std::uint64_t ckpt_st[5]{};
                if (qwen_checkpoint_trial_stats) {
                    qwen_checkpoint_trial_stats(ckpt_st);
                }
                ex["mtp_speculative"] = {
                    {"configured", mtp_decoder.stats_.configured},
                    {"active", mtp_decoder.active()},
                    {"model_nextn_layers", model ? llama_model_n_layer_nextn(model) : 0},
                    {"drafts", mtp_decoder.stats_.drafts},
                    {"accepted", mtp_decoder.stats_.accepted},
                    {"rejected", mtp_decoder.stats_.rejected},
                    {"acceptance_rate", mtp_acc_rate},
                    {"gpu_rollbacks", mtp_decoder.stats_.gpu_rollbacks},
                    {"recovery_batches", mtp_decoder.stats_.recovery_batches},
                    {"fallback_requests", mtp_decoder.stats_.fallback_requests},
                    {"mtp2_drafts", mtp_decoder.stats_.mtp2_drafts},
                    {"mtp2_accepted", mtp_decoder.stats_.mtp2_accepted},
                    {"mtp3_drafts", mtp_decoder.stats_.mtp3_drafts},
                    {"mtp3_accepted", mtp_decoder.stats_.mtp3_accepted},
                    {"ngram_drafts", mtp_decoder.stats_.ngram_drafts},
                    {"ngram_accepted", mtp_decoder.stats_.ngram_accepted},
                    {"multi_accept_steps", mtp_decoder.stats_.multi_accept_steps},
                    {"width4_accept_steps", mtp_decoder.stats_.width4_accept_steps},
                    {"ckpt_vk_batches", ckpt_st[2]},
                    {"ckpt_vk_tensors", ckpt_st[3]},
                    {"ckpt_individual_fallbacks", ckpt_st[4]}
                };
            }
            if (engine) {
                if (const auto c = engine->expert_cache_metrics()) {
                    ex["expert_cache"] = {{"hits", c->hits}, {"misses", c->misses},
                        {"uploaded_bytes", c->uploaded_bytes}};
                }
            }
            return ex;
        };
        std::mutex runtime_status_mutex;
        Json cached_runtime_status = build_runtime_status_unlocked();
        auto publish_runtime_status = [&]() {
            Json snap = build_runtime_status_unlocked();
            std::lock_guard<std::mutex> lk(runtime_status_mutex);
            cached_runtime_status = std::move(snap);
        };

        auto execute_api_job = [&](const std::shared_ptr<qwen_api::ApiJob> & job,
                                   const std::function<void(const std::string &)> & on_piece) {
            struct StatusPublishGuard {
                std::function<void()> publish;
                ~StatusPublishGuard() {
                    try { if (publish) publish(); } catch (...) {}
                }
            } status_guard{publish_runtime_status};
            if (job->cancelled.load() || job->disconnected.load()) {
                job->finish_reason = "stop";
                job->ok = true;
                return;
            }
            qwen_app_select_Q2_reader(1);
#if defined(QWEN4_NATIVE_TITLE)
            qwen_app_select_Q2_bundle(false);
            qwen_app_select_Q2_normal_IO(0);
#else
            qwen_app_select_Q2_bundle(true);
            qwen_app_select_Q2_normal_IO(5);
            qwen_app_select_current_bundle(true);
            qwen_app_io_trial_select(first_request_pending);
#endif
            qwen_app_complete_predictive_expert();

            if (!engine_initialized || (engine && engine->failed() && !qwen_native_faulted())) {
                qwen_native_driver_begin();
                engine.reset();
                qwen_native_driver_complete();
                qwen_app_configure_predictive_cache(false);

                qwen_native_driver_begin();
                qwen_app_select_Q2_probation(true);
                qwen_app_select_Q2_temporal(0);
                if (qwen_app_small_rows_select) qwen_app_small_rows_select(true);
                qwen_app_row_cache_select(true, true);
                qwen_app_protection_begin(true, true);
#if defined(QWEN4_NATIVE_TITLE)
                qwen_app_select_output_Q8_slots(qwen_app_moe_actual_slots ? qwen_app_moe_actual_slots() : 3456u);
#else
                qwen_app_select_output_Q8_slots(qwen_app_moe_actual_slots ? qwen_app_moe_actual_slots() : 3712u);
#endif
                llama_memory_clear(llama_get_memory(context), true);
                qwen_resident_cache_reset_stats reset_st{};
                qwen_app_reset_resident_expert_cache(&reset_st);
#if defined(QWEN4_NATIVE_TITLE)
                qwen_app_route_begin(5u);
#else
                qwen_app_route_begin(14);
#endif
                engine = std::make_unique<qwen_app::LlamaEngine>(model, context, prefill_tokens);
                qwen_app::PrefixCacheHelper::set_engine_prefill_tokens(
                    *engine, std::max<std::uint32_t>(configured_prefill_tokens, 256u));
                constexpr auto noop_gpu_boundary = +[]() noexcept {};
                engine->set_gpu_boundaries(noop_gpu_boundary, noop_gpu_boundary,
                                           qwen_native_driver_retain, nullptr);
                qwen_native_driver_complete();
                qwen_app::configure_native_six_bank_refill(false);
                engine_initialized = true;
                publish_runtime_status();
            }

            const auto t0 = qwen_app::ProfileClock::now();
            const auto prompt_tokens = engine->tokenize(job->req.rendered_prompt);
            job->metrics.prompt_tokens = prompt_tokens;
            job->metrics.tokenize_ms = double(qwen_app::profile_elapsed_ns(t0)) / 1e6;

            if (prompt_tokens == 0 || prompt_tokens >= n_ctx_live) {
                job->ok = false;
                job->http_status = 400;
                job->error_type = "invalid_request_error";
                job->error_code = "context_length_exceeded";
                job->error_message = "Prompt length " + std::to_string(prompt_tokens) +
                    " exceeds available context window " + std::to_string(n_ctx_live);
                return;
            }

            struct RequestGpuBoundary {
                bool completed = false;
                RequestGpuBoundary() { qwen_native_driver_begin(); }
                void complete() {
                    qwen_native_driver_complete();
                    completed = true;
                }
                ~RequestGpuBoundary() {
                    if (!completed) qwen_native_driver_retain();
                }
            } request_gpu_boundary;

            if (!first_request_pending) {
                qwen_app_row_cache_select(true, false);
                qwen_app_protection_begin(true, false);
                qwen_app_route_phase(false);
            }
            first_request_pending = false;

            const std::uint32_t max_out = std::min<std::uint32_t>(
                job->req.max_tokens > 0 ? job->req.max_tokens : 1u,
                n_ctx_live - prompt_tokens);

            const auto t_pre = qwen_app::ProfileClock::now();
            prefix_cache.prefill_cached(*engine, n_ctx_live, job->req.rendered_prefix, max_out);
            job->metrics.prefill_ms = double(qwen_app::profile_elapsed_ns(t_pre)) / 1e6;
            qwen_app_route_phase(true);
            publish_runtime_status();

            auto t_first_token = t0;
            bool have_first_token = false;
            bool stopped_eos = false;
            bool stopped_cancel = false;
            std::vector<llama_token> generated_ids;
            generated_ids.reserve(max_out);
            {
                qwen_api_opt::DecodeAsyncGuard decode_async_guard;
                auto on_emitted_token = [&](llama_token tok_id, const std::string & piece) {
                    generated_ids.push_back(tok_id);
                    ++job->metrics.generated_tokens;
                    if (!have_first_token) {
                        t_first_token = qwen_app::ProfileClock::now();
                        have_first_token = true;
                        job->metrics.ttft_ms = double(qwen_app::profile_elapsed_ns(t0)) / 1e6;
                    } else {
                        job->metrics.decode_ms = double(qwen_app::profile_elapsed_ns(t_first_token)) / 1e6;
                        if (job->metrics.decode_ms > 0.0) {
                            job->metrics.decode_tokens_per_second =
                                (1000.0 * double(job->metrics.generated_tokens - 1)) / job->metrics.decode_ms;
                        }
                    }
                    on_piece(piece);
                };

                bool ran_mtp = false;
                if (mtp_decoder.is_synced_at(llama_pos(prompt_tokens))) {
                    ran_mtp = qwen_app::PrefixCacheHelper::generate_with_mtp(
                        *engine,
                        mtp_decoder,
                        max_out,
                        n_ctx_live,
                        [&]() { return job->cancelled.load() || job->disconnected.load(); },
                        on_emitted_token,
                        stopped_eos,
                        stopped_cancel);
                } else if (mtp_decoder.active()) {
                    ++mtp_decoder.stats_.fallback_requests;
                }

                if (!ran_mtp) {
                    const bool ran_target_greedy = qwen_app::PrefixCacheHelper::generate_target_only(
                        *engine,
                        max_out,
                        n_ctx_live,
                        [&]() { return job->cancelled.load() || job->disconnected.load(); },
                        on_emitted_token,
                        [&]() {
                            if (qwen_reset_vk_serialized_flops_cap) {
                                qwen_reset_vk_serialized_flops_cap();
                            }
                        },
                        stopped_eos,
                        stopped_cancel);
                    if (!ran_target_greedy) {
                        for (std::uint32_t step = 0; step < max_out; ++step) {
                            if (job->cancelled.load() || job->disconnected.load()) {
                                stopped_cancel = true;
                                break;
                            }
                            if (qwen_reset_vk_serialized_flops_cap) {
                                qwen_reset_vk_serialized_flops_cap();
                            }
                            const auto tok = engine->next();
                            qwen_app_protection_commit();
                            if (tok.end_of_generation) {
                                stopped_eos = true;
                                break;
                            }
                            on_emitted_token(tok.id, tok.piece);
                            if (job->cancelled.load() || job->disconnected.load()) {
                                stopped_cancel = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (!stopped_cancel && !generated_ids.empty()) {
                (void)prefix_cache.capture_turn_end(*engine, generated_ids, n_ctx_live);
            }
            engine->finish();
            qwen_app_complete_predictive_expert();
            request_gpu_boundary.complete();
            if (qwen_p4_prewarm_enabled && qwen_app_moe_save_residency) {
                std::uint32_t act_s = 0, occ_s = 0, pw_s = 0, pw_prim = 0, pw_part = 0;
                double pw_ms = 0.0;
                std::uint64_t pw_saves = 0;
                if (qwen_app_moe_prewarm_stats) {
                    qwen_app_moe_prewarm_stats(&act_s, &occ_s, &pw_s, &pw_prim, &pw_part, &pw_ms, &pw_saves);
                }
                if (act_s > 0 && occ_s >= (act_s * 3u) / 4u && (pw_saves == 0 || ((req_ordinal + 1u) % 8u) == 0u)) {
                    (void)qwen_app_moe_save_residency(qwen_p4_residency_path.c_str());
                }
            }

            job->metrics.total_ms = double(qwen_app::profile_elapsed_ns(t0)) / 1e6;
            job->finish_reason = (stopped_eos || stopped_cancel) ? "stop" : "length";
            job->ok = true;
            ++req_ordinal;
        };

        auto on_api_ready = [&](const Json & info) {
            try {
                write_fresh_report(qwen_active_runtime_dir + "/openai-api-ready.json", info);
            } catch (...) {}
        };

        auto status_extra = [&]() -> Json {
            Json ex;
            {
                std::lock_guard<std::mutex> lk(runtime_status_mutex);
                ex = cached_runtime_status;
            }
            if (ex.contains("prefix_cache") && ex["prefix_cache"].is_object()) {
                ex["prefix_cache"]["available_direct_bytes"] = qwen_api_opt::query_available_direct_bytes();
                ex["prefix_cache"]["available_flexible_bytes"] = qwen_api_opt::query_available_flexible_bytes();
            }
            return ex;
        };

        auto on_server_idle = [&]() {
            bool changed = false;
            if (prefix_cache.persist_one_dirty_slot_if_any()) {
                changed = true;
            }
            if (qwen_p4_prewarm_enabled && qwen_app_moe_save_residency) {
                std::uint32_t act_s = 0, occ_s = 0, pw_s = 0, pw_prim = 0, pw_part = 0;
                double pw_ms = 0.0;
                std::uint64_t pw_saves = 0;
                if (qwen_app_moe_prewarm_stats) {
                    qwen_app_moe_prewarm_stats(&act_s, &occ_s, &pw_s, &pw_prim, &pw_part, &pw_ms, &pw_saves);
                }
                if (act_s > 0 && occ_s >= (act_s * 3u) / 4u && pw_saves == 0) {
                    if (qwen_app_moe_save_residency(qwen_p4_residency_path.c_str())) {
                        changed = true;
                    }
#if defined(QWEN4_NATIVE_TITLE)
                    if (qwen_shadow_save_coact) {
                        (void)qwen_shadow_save_coact(qwen_p4_coact_path.c_str());
                    }
#endif
                }
            }
            if (changed) {
                publish_runtime_status();
            }
        };

        qwen_api::serve_openai_api(
            api_bind, api_port, api_model_id, chat_template_str, n_ctx_live,
            execute_api_job, on_api_ready, qwen_native_stage, status_extra,
            [] { return qwen_native_faulted(); }, nullptr, on_server_idle);
        return 0;
    } catch (const std::exception & e) {
        try {
#if defined(QWEN4_NATIVE_TITLE)
            const std::string err_dir = qwen_runtime_dir.empty() ? std::string("/app0/qwen4-runtime") : qwen_runtime_dir;
#else
            const std::string err_dir = qwen_runtime_dir.empty() ? std::string("/app0/qwen-runtime") : qwen_runtime_dir;
#endif
            write_fresh_report(err_dir + "/openai-api-error.json",
                {{"error", e.what()}, {"pid", qwen_api::current_process_id()}, {"faulted", qwen_native_faulted()}});
        } catch (...) {}
        qwen_native_stage(e.what());
        for (;;) (void)usleep(1000000);
    } catch (...) {
        try {
#if defined(QWEN4_NATIVE_TITLE)
            const std::string err_dir = qwen_runtime_dir.empty() ? std::string("/app0/qwen4-runtime") : qwen_runtime_dir;
#else
            const std::string err_dir = qwen_runtime_dir.empty() ? std::string("/app0/qwen-runtime") : qwen_runtime_dir;
#endif
            write_fresh_report(err_dir + "/openai-api-error.json",
                {{"error", "unknown exception"}, {"pid", qwen_api::current_process_id()}, {"faulted", qwen_native_faulted()}});
        } catch (...) {}
        for (;;) (void)usleep(1000000);
    }
}
