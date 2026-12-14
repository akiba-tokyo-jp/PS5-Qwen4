#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Validate completed aggregate wall intervals without claiming GPU timestamps."""
FIELDS = {
    'source_bytes', 'source_chunks', 'source_completed_windows', 'source_headroom_ns',
    'source_handle_ns', 'source_read_ns', 'source_consumer_ns', 'process_calls',
    'process_ns', 'synchronize_ns', 'checkpoint_ns', 'work_guard_ns', 'stage_observer_ns'}


def validate_first_performance(record, aggregate, first, *, split_sources=False):
    # The first terminal owns request-specific batching metadata. Its numerical
    # result must still agree exactly with the complete lifecycle aggregate.
    for key in ('metrics','token_ids','output_bytes','stop_reason'):
        if key not in first or first[key] != aggregate.get(key):
            raise ValueError('First performance terminal differs from the aggregate')
    if ('prefill_batch_tokens' in aggregate and
            aggregate['prefill_batch_tokens'] != first.get('prefill_batch_tokens')):
        raise ValueError('Aggregate and first-terminal prefill widths differ')
    return validate_performance(record, first, split_sources=split_sources)


def validate_backpressure(record,*,postload_scope=None):
    schema=record.get('schema')
    limits={'ps5-qwen-memory-backpressure-v1':(2000,10000),'ps5-qwen-memory-backpressure-v2':(20000,60000)}
    if schema not in limits:raise ValueError('Unknown memory backpressure policy')
    boundary,total=limits[schema]
    required=dict(schema=schema,enabled=True,
        maximum_boundary_wait_ms=boundary,maximum_total_wait_ms=total,poll_interval_ms=100,
        memory_reserves_unchanged=True,IO_or_GPU_operations_retried=False,last_qualified=True,
        kernel_page_size=16384,kernel_extra_margin_bytes=4 << 20)
    scoped=postload_scope is not None
    if scoped:
        exact=dict(activated_after_model_and_upload_retirement=True,activated_after_original_context=False,
            original_setup_GPU_floor=1154,selected_context_entry_pages=1005,context_allowance_pages=43,
            selected_kernel_minimum_pages=898,observed_OS_reserved_pages=206,selected_operational_floor_pages=962,
            original_wait_and_retirement_guards=True,OS_reserve_counter_unchanged=True,universal_peak_bound_established=False)
        if(schema!='ps5-qwen-memory-backpressure-v2' or type(postload_scope)is not dict or any(type(postload_scope.get(k))is not type(v)or postload_scope[k]!=v for k,v in exact.items())or
           type(postload_scope.get('free_pages_at_activation'))is not int or postload_scope['free_pages_at_activation']<1005):
            raise ValueError('Explicit native postload/context pricing evidence required')
        required.update(memory_reserves_unchanged=False,kernel_extra_margin_bytes=64*16384,
            CPU_metadata_scope_active=False,post_context_OS_reserve_scope_active=True,
            OS_reserve_counter_unchanged=True,kernel_minimum_threshold_preserved=True,
            kernel_minimum_pages=898,kernel_reserved_pages=206)
    if any(type(record.get(k)) is not type(v) or record[k]!=v for k,v in required.items()):
        raise ValueError('Memory backpressure scope differs')
    counters=['observations','pressure_events','recovered_admissions','cumulative_wait_ns',
        'pause_calls','kernel_free_pages','kernel_minimum_pages','kernel_reserved_pages']
    if any(type(record.get(k)) is not int or not 0<=record[k]<2**63 for k in counters):
        raise ValueError('Memory backpressure counters differ')
    if (not record['observations'] or record['pressure_events']!=record['recovered_admissions'] or
        not 0<record['kernel_reserved_pages']<=record['kernel_minimum_pages'] or
        record['pressure_events']>record['pause_calls'] or
        record['cumulative_wait_ns']>total*1_000_000 or record['pause_calls']>total//100 or
        (record['pause_calls']==0)!=(record['cumulative_wait_ns']==0) or
        record['kernel_free_pages']<record['kernel_minimum_pages']+(64 if scoped else max(record['kernel_reserved_pages'],256))):
        raise ValueError('A pressure admission lacks bounded recovery')
    return record


def validate_performance(record, result, *, split_sources=False, checkpoint_validation=None, prefix_validation=None,
                         speculative_validation=None,reused_prompt_tokens=0):
    schema = record.get('schema')
    speculative=schema=='ps5-qwen-completed-performance-v6'
    if speculative and (speculative_validation is None or checkpoint_validation is not None or prefix_validation is not None):
        raise ValueError('Width-two timing requires its independent completed native request proof')
    if not speculative and speculative_validation is not None:
        raise ValueError('A speculative request cannot use a single-token performance schema')
    if type(split_sources) is not bool or (split_sources and schema not in (
            'ps5-qwen-completed-performance-v4', 'ps5-qwen-completed-performance-v5', 'ps5-qwen-completed-performance-v6')):
        raise ValueError('Split source accounting requires an admitted selected schedule')
    if (schema not in tuple('ps5-qwen-completed-performance-v'+str(v) for v in range(1,7)) or
        record.get('process_includes_source_and_backend_work') is not True or
        record.get('GPU_timestamp_queries') is not False or
        record.get('hot_path_logs_added') is not speculative or record.get('GPU_operations_added') is not speculative):
        raise ValueError('Performance measurement scope differs')
    delta = record.get('delta', {})
    fields = FIELDS | ({'source_parallel_batches'} if schema.endswith('v2') else
        {'source_pipeline_batches', 'source_worker_read_ns', 'source_worker_dispatch_ns'} if schema.endswith(('v3','v4','v5','v6')) else set())
    if schema.endswith(('v4','v5','v6')):
        fields |= {'source_parallel_batches','source_coalesced_batches','source_selected_serial_batches',
                   'source_physical_read_bytes','source_physical_read_calls'}
    padded=record.get('owned_padded_bank_IO',False)
    if type(padded) is not bool or (padded and not schema.endswith(('v4','v5','v6'))):
        raise ValueError('Owned bank I/O requires selected source accounting')
    if padded:
        fields |= {'source_direct_bank_bytes','source_direct_bank_reads','source_padded_scatter_bytes'}
    if set(delta) != fields or any(type(v) is not int or not 0 <= v < 2**63 for v in delta.values()):
        raise ValueError('Invalid completed performance counters')
    if padded and (delta['source_direct_bank_bytes']!=3276800*delta['source_direct_bank_reads'] or
            delta['source_direct_bank_bytes']+delta['source_padded_scatter_bytes']>delta['source_bytes'] or
            delta['source_direct_bank_reads']>delta['source_physical_read_calls'] or
            delta['source_direct_bank_reads']>delta['source_chunks']):
        raise ValueError('Direct bank payload/read/scatter accounting differs')
    if schema.endswith('v2') and (record.get('source_read_ns_is_batch_wall_time') is not True or
        record.get('maximum_parallel_source_reads') != 2 or
        not 0 < delta['source_parallel_batches'] <= delta['source_chunks'] // 2):
        raise ValueError('Parallel reads lack bounded completed batch evidence')
    if schema.endswith('v3') and (record.get('source_read_ns_is_producer_wait_time') is not True or
        record.get('maximum_parallel_source_reads') != 1 or record.get('worker_times_overlap_consumers') is not True or
        not 0 < delta['source_pipeline_batches'] <= delta['source_chunks'] // 2 or delta['source_worker_read_ns'] <= 0):
        raise ValueError('Source pipelining lacks single-read completion evidence')
    if schema.endswith(('v4','v5','v6')) and (record.get('source_read_ns_is_producer_wait_time') is not True or
        record.get('maximum_parallel_source_reads') != 2 or record.get('file_range_schedule_enabled') is not True or
        record.get('physical_read_bytes_include_alignment') is not True or
        delta['source_physical_read_bytes'] < delta['source_bytes'] or
        delta['source_parallel_batches']+delta['source_coalesced_batches']+delta['source_selected_serial_batches'] > delta['source_chunks']//2):
        raise ValueError('Selected source scheduling lacks exact bounded completion evidence')
    if schema.endswith(('v4','v5','v6')):
        joined = delta['source_selected_serial_batches'] - delta['source_pipeline_batches']
        extra = delta['source_physical_read_calls'] - (delta['source_chunks'] - delta['source_coalesced_batches'])
        # A split fallback pair completes two logical windows without the worker.
        # Each window is smaller than a part and can add at most one read.
        if split_sources:
            if (not 0 <= joined <= delta['source_chunks']//2 or not joined <= extra <= 2*joined or
                    delta['source_physical_read_bytes'] > delta['source_bytes'] +
                    32768*delta['source_physical_read_calls']):
                raise ValueError('Split fragments exceed bounded physical read accounting')
        elif joined != 0 or extra != 0:
            raise ValueError('Unsplit source physical read accounting differs')
    metrics = result['metrics']
    reason = result['stop_reason']
    if reason not in ('end_of_generation', 'output_token_limit'):
        raise ValueError('Performance requires completed generation')
    width = 1
    if schema.endswith(('v5','v6')):
        width = record.get('prefill_batch_tokens')
        if (type(width) is not int or width not in (2,4) or
            type(result.get('prefill_batch_tokens')) is not int or result['prefill_batch_tokens'] != width or
            (not speculative and(type(record.get('generated_token_batch_tokens')) is not int or record['generated_token_batch_tokens'] != 1))or
            record.get('all_prompt_outputs_requested') is not True):
            raise ValueError('Batched prefill scope differs')
    expected = (metrics['prompt_tokens'] + width - 1)//width + metrics['generated_tokens'] - (reason == 'output_token_limit')
    if type(reused_prompt_tokens)is not int or reused_prompt_tokens not in(0,30):
        raise ValueError('Explicit complete-prompt reuse accounting required')
    if reused_prompt_tokens:
        if(width!=4 or metrics['prompt_tokens']!=30 or metrics['generated_tokens']!=22 or result.get('ordinal')!=2 or
           reason!='end_of_generation' or speculative or checkpoint_validation is not None or prefix_validation is not None):
            raise ValueError('Combined prefix timing requires the exact qualified second API request')
        expected=22
    if speculative:
        from model_free_speculation_result import counters
        count=counters(speculative_validation)
        if (record.get('ordinary_generated_token_batch_tokens')!=1 or record.get('target_verification_batch_tokens')!=2 or
            record.get('speculation')!=count or result.get('ordinal')!=2 or width!=4):
            raise ValueError('Completed width-two counters differ from their native request proof')
        expected+=count['rejected']-count['queued_bonus_samples']
    if checkpoint_validation is not None:
        from model_checkpoint_result import checkpoint_process_geometry
        if width!=4:raise ValueError('Checkpoint replay accounting requires the qualified four-token path')
        expected=len(checkpoint_process_geometry(result,checkpoint_validation))
    if prefix_validation is not None:
        from prefix_reuse_result import prefix_process_geometry
        if checkpoint_validation is not None or width!=4:raise ValueError('Prefix and replay accounting require independent original four-token paths')
        expected=len(prefix_process_geometry(result,prefix_validation))
    if delta['process_calls'] != expected or delta['process_ns'] <= 0:
        raise ValueError('Completed decode call count differs')
    if not delta['source_chunks'] or delta['source_chunks'] != delta['source_completed_windows']:
        raise ValueError('A measured source window lacks completion')
    source_ns = sum(delta[k] for k in ('source_headroom_ns', 'source_handle_ns',
                                     'source_read_ns', 'source_consumer_ns'))
    decode_ns = delta['process_ns'] + delta['synchronize_ns']
    if delta['source_read_ns'] <= 0 or source_ns > decode_ns:
        raise ValueError('Source intervals exceed their enclosing decode interval')
    return dict(delta=delta, measured_source_wall_fraction=source_ns / decode_ns,
                GPU_compute_time_qualified=False,
                deliberate_state_validation_replays_included=checkpoint_validation is not None,
                speculative_verification_included=speculative,
                prefix_reused_prompt_tokens=reused_prompt_tokens or (30 if prefix_validation is not None and prefix_validation['prefix_reuse_enabled']and result.get('ordinal')==2 else 0))
