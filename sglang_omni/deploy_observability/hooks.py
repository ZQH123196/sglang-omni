# SPDX-License-Identifier: Apache-2.0
"""Never-raising hooks that feed deployment observability metrics."""

from __future__ import annotations

import logging
import os
import threading
import time
import weakref
from collections.abc import Mapping
from dataclasses import dataclass

from sglang_omni.deploy_observability import gpu_sampler
from sglang_omni.deploy_observability import metrics as deploy_metrics

LOGGER = logging.getLogger(__name__)
SCHEDULER_SAMPLE_MIN_INTERVAL_SECONDS = 1.0
MAX_AUDIO_TOKEN_INTEGRATION_SECONDS = 10.0
SCHEDULER_SAMPLE_STATES: weakref.WeakKeyDictionary[object, "SchedulerSampleState"] = (
    weakref.WeakKeyDictionary()
)
FALLBACK_SCHEDULER_SAMPLE_STATES: dict[int, "SchedulerSampleState"] = {}
FALLBACK_SCHEDULER_SAMPLE_STATE_LIMIT = 64
SCHEDULER_STATE_LOCK = threading.Lock()
POOL_USED_ATTRIBUTE_NAMES = (
    "used_rows",
    "num_used_rows",
    "used",
    "in_use_rows",
    "allocated_rows",
    "active_rows",
)
POOL_CAPACITY_ATTRIBUTE_NAMES = (
    "capacity_rows",
    "capacity",
    "max_rows",
    "size",
)


@dataclass
class SchedulerSampleState:
    """Per-scheduler throttle and throughput integration state."""

    last_sample_monotonic: float | None = None


def read_attribute(target: object | None, name: str) -> object | None:
    """Read an attribute without ever raising."""
    if target is None:
        return None
    else:
        pass
    try:
        return getattr(target, name)
    except Exception:
        return None
    else:
        pass


def read_number_attribute(
    target: object | None,
    names: tuple[str, ...],
) -> float | None:
    """Return the first finite numeric attribute from names."""
    for name in names:
        value = read_attribute(target, name)
        if value is None or callable(value):
            continue
        else:
            pass
        number = deploy_metrics.finite_float(value)
        if number is not None:
            return number
        else:
            pass
    return None


def call_object_method(target: object | None, name: str) -> object | None:
    """Call a zero-argument method on target without raising."""
    method = read_attribute(target, name)
    if callable(method):
        try:
            return method()
        except Exception:
            return None
        else:
            pass
    else:
        return None


def resolve_scheduler_state(
    scheduler: object | None,
) -> SchedulerSampleState | None:
    """Fetch or create per-scheduler state; tolerate weakref-hostile objects."""
    if scheduler is None:
        return None
    else:
        pass
    try:
        with SCHEDULER_STATE_LOCK:
            state = SCHEDULER_SAMPLE_STATES.get(scheduler)
            if state is None:
                state = SchedulerSampleState()
                SCHEDULER_SAMPLE_STATES[scheduler] = state
            else:
                pass
        return state
    except TypeError:
        with SCHEDULER_STATE_LOCK:
            if len(FALLBACK_SCHEDULER_SAMPLE_STATES) > (
                FALLBACK_SCHEDULER_SAMPLE_STATE_LIMIT
            ):
                FALLBACK_SCHEDULER_SAMPLE_STATES.clear()
            else:
                pass
            fallback_key = id(scheduler)
            fallback_state = FALLBACK_SCHEDULER_SAMPLE_STATES.get(fallback_key)
            if fallback_state is None:
                fallback_state = SchedulerSampleState()
                FALLBACK_SCHEDULER_SAMPLE_STATES[fallback_key] = fallback_state
            else:
                pass
        return fallback_state
    except Exception:
        return None


def scheduler_sample_is_enabled(scheduler: object) -> bool:
    """Skip non-logging ranks when upstream scheduler metrics are disabled."""
    reporter = read_attribute(scheduler, "metrics_reporter")
    if reporter is None:
        return True
    else:
        pass
    current_enabled = read_attribute(reporter, "current_scheduler_metrics_enabled")
    is_logging_rank = read_attribute(reporter, "is_stats_logging_rank")
    if current_enabled is False and is_logging_rank is False:
        return False
    else:
        return True


def resolve_scheduler_dp_rank(
    scheduler: object | None,
    explicit_dp_rank: object | None,
) -> object | None:
    """Resolve a scheduler dp_rank label from explicit value, scheduler, or env."""
    if explicit_dp_rank is not None:
        return explicit_dp_rank
    else:
        pass
    if scheduler is not None:
        rank = read_attribute(scheduler, "attn_dp_rank")
        if rank is not None:
            return rank
        else:
            pass
    else:
        pass
    return os.environ.get("SGLANG_OMNI_DP_RANK")


def read_extra_metric_labels(target: object | None) -> Mapping[str, object] | None:
    """Read upstream engine extra_metric_labels from a scheduler or runner."""
    if target is None:
        return None
    else:
        pass
    direct_labels = read_attribute(target, "extra_metric_labels")
    if isinstance(direct_labels, Mapping):
        return direct_labels
    else:
        pass
    server_args = read_attribute(target, "server_args")
    labels = read_attribute(server_args, "extra_metric_labels")
    if isinstance(labels, Mapping):
        return labels
    else:
        pass
    tp_worker = read_attribute(target, "tp_worker")
    worker_server_args = read_attribute(tp_worker, "server_args")
    labels = read_attribute(worker_server_args, "extra_metric_labels")
    if isinstance(labels, Mapping):
        return labels
    else:
        return None


def resolve_stage_replica_id(
    explicit_stage_replica: object | None,
    *targets: object | None,
) -> object | None:
    """Resolve stage_replica from an explicit value or upstream metric labels."""
    if explicit_stage_replica is not None and str(explicit_stage_replica).strip():
        return explicit_stage_replica
    else:
        pass
    for target in targets:
        labels = read_extra_metric_labels(target)
        if labels is not None:
            stage_replica = labels.get("stage_replica")
            if stage_replica is not None and str(stage_replica).strip():
                return stage_replica
            else:
                pass
        else:
            pass
    return None


def read_running_requests(scheduler: object | None) -> float | None:
    """Read the current scheduler running request count."""
    if scheduler is None:
        return None
    else:
        pass
    batch = read_attribute(scheduler, "running_batch")
    if batch is not None:
        requests = read_attribute(batch, "reqs")
        if requests is not None:
            try:
                return float(len(requests))
            except Exception:
                pass
        else:
            pass
    else:
        pass
    running_requests = read_attribute(scheduler, "running_reqs")
    if running_requests is not None:
        try:
            return float(len(running_requests))
        except Exception:
            return None
        else:
            pass
    else:
        return None


def read_queue_requests(scheduler: object | None) -> float | None:
    """Read the current waiting queue length."""
    waiting_queue = read_attribute(scheduler, "waiting_queue")
    if waiting_queue is not None:
        try:
            return float(len(waiting_queue))
        except Exception:
            return None
        else:
            pass
    else:
        return None


def read_stats_metric(
    scheduler: object | None,
    metric_name: str,
) -> float | None:
    """Read a SchedulerStats field through the upstream reporter."""
    reporter = read_attribute(scheduler, "metrics_reporter")
    stats = read_attribute(reporter, "stats")
    return deploy_metrics.finite_float(read_attribute(stats, metric_name))


def read_kv_token_usage_ratio(scheduler: object | None) -> float | None:
    """Read live KV token usage ratio, falling back to reporter stats."""
    observer = read_attribute(scheduler, "pool_stats_observer")
    if observer is not None:
        pool_stats = call_object_method(observer, "get_pool_stats")
        if pool_stats is not None:
            usage_getter = read_attribute(pool_stats, "get_max_pool_usage")
            if callable(usage_getter):
                try:
                    usage = deploy_metrics.finite_float(usage_getter())
                except Exception:
                    usage = None
                else:
                    pass
                if usage is not None:
                    return usage
                else:
                    pass
            else:
                pass
        else:
            pass
    else:
        pass
    return read_stats_metric(scheduler, "token_usage")


def read_decode_throughput(scheduler: object | None) -> float | None:
    """Read the latest decode throughput value."""
    throughput = read_stats_metric(scheduler, "gen_throughput")
    if throughput is not None:
        return throughput
    else:
        pass
    reporter = read_attribute(scheduler, "metrics_reporter")
    return deploy_metrics.finite_float(
        read_attribute(reporter, "last_gen_throughput")
    )


def read_kv_admit_deferred_delta(scheduler: object | None) -> float | None:
    """Count one deferred admission when the KV hold is paused with waiters."""
    if scheduler is None:
        return None
    else:
        pass
    paused = read_attribute(scheduler, "is_kv_admission_paused")
    waiting_queue = read_attribute(scheduler, "waiting_queue")
    if paused is True and waiting_queue is not None:
        try:
            if len(waiting_queue) > 0:
                return 1.0
            else:
                return None
        except Exception:
            return None
        else:
            pass
    else:
        return None


def compute_audio_tokens_delta(
    throughput: float | None,
    elapsed_seconds: float,
) -> float | None:
    """Integrate decode throughput over the sample interval."""
    if throughput is None or throughput <= 0.0 or elapsed_seconds <= 0.0:
        return None
    else:
        pass
    bounded_elapsed = min(elapsed_seconds, MAX_AUDIO_TOKEN_INTEGRATION_SECONDS)
    return throughput * bounded_elapsed


def record_scheduler_sample(
    scheduler: object | None = None,
    *,
    dp_rank: object | None = None,
    stage_replica: object | None = None,
    running_requests: object | None = None,
    queue_requests: object | None = None,
    kv_token_usage_ratio: object | None = None,
    decode_throughput_tokens_per_sec: object | None = None,
    generated_audio_tokens_delta: object | None = None,
    kv_admit_deferred_delta: object | None = None,
    force: bool = False,
) -> None:
    """Record one scheduler sample; never raise to the inference loop."""
    try:
        record_scheduler_sample_inner(
            scheduler,
            dp_rank=dp_rank,
            stage_replica=stage_replica,
            running_requests=running_requests,
            queue_requests=queue_requests,
            kv_token_usage_ratio=kv_token_usage_ratio,
            decode_throughput_tokens_per_sec=decode_throughput_tokens_per_sec,
            generated_audio_tokens_delta=generated_audio_tokens_delta,
            kv_admit_deferred_delta=kv_admit_deferred_delta,
            force=force,
        )
    except Exception:
        LOGGER.debug("deploy observability scheduler sample failed", exc_info=True)


def record_scheduler_sample_inner(
    scheduler: object | None,
    *,
    dp_rank: object | None,
    stage_replica: object | None,
    running_requests: object | None,
    queue_requests: object | None,
    kv_token_usage_ratio: object | None,
    decode_throughput_tokens_per_sec: object | None,
    generated_audio_tokens_delta: object | None,
    kv_admit_deferred_delta: object | None,
    force: bool,
) -> None:
    """Implement throttled scheduler metric extraction and updates."""
    if scheduler is not None and not scheduler_sample_is_enabled(scheduler):
        return
    else:
        pass
    state = resolve_scheduler_state(scheduler)
    now = time.monotonic()
    if (
        state is not None
        and not force
        and state.last_sample_monotonic is not None
        and now - state.last_sample_monotonic
        < SCHEDULER_SAMPLE_MIN_INTERVAL_SECONDS
    ):
        return
    else:
        pass
    elapsed_seconds = 0.0
    if state is not None and state.last_sample_monotonic is not None:
        elapsed_seconds = now - state.last_sample_monotonic
    else:
        pass
    if state is not None:
        state.last_sample_monotonic = now
    else:
        pass
    resolved_dp_rank = resolve_scheduler_dp_rank(scheduler, dp_rank)
    resolved_stage_replica = resolve_stage_replica_id(stage_replica, scheduler)
    effective_running = (
        running_requests
        if running_requests is not None
        else read_running_requests(scheduler)
    )
    effective_queue = (
        queue_requests
        if queue_requests is not None
        else read_queue_requests(scheduler)
    )
    effective_kv_usage = (
        kv_token_usage_ratio
        if kv_token_usage_ratio is not None
        else read_kv_token_usage_ratio(scheduler)
    )
    effective_throughput = (
        decode_throughput_tokens_per_sec
        if decode_throughput_tokens_per_sec is not None
        else read_decode_throughput(scheduler)
    )
    deploy_metrics.set_scheduler_metrics(
        resolved_dp_rank,
        running_requests=effective_running,
        queue_requests=effective_queue,
        kv_token_usage_ratio=effective_kv_usage,
        decode_throughput_tokens_per_sec=effective_throughput,
        stage_replica=resolved_stage_replica,
    )
    throughput_value = deploy_metrics.finite_float(effective_throughput)
    audio_delta = generated_audio_tokens_delta
    if audio_delta is None:
        audio_delta = compute_audio_tokens_delta(throughput_value, elapsed_seconds)
    else:
        pass
    deploy_metrics.add_generated_audio_tokens(
        resolved_dp_rank,
        audio_delta,
        stage_replica=resolved_stage_replica,
    )
    deferred_delta = kv_admit_deferred_delta
    if deferred_delta is None:
        deferred_delta = read_kv_admit_deferred_delta(scheduler)
    else:
        pass
    deploy_metrics.add_kv_admit_deferred(
        resolved_dp_rank,
        deferred_delta,
        stage_replica=resolved_stage_replica,
    )


def resolve_pool_object(target: object | None) -> object | None:
    """Resolve a runner, model, or pool object into the decode-state pool."""
    if target is None:
        return None
    else:
        pass
    direct_state_pool = read_attribute(target, "state_pool")
    if direct_state_pool is not None:
        return direct_state_pool
    else:
        pass
    model = read_attribute(target, "model")
    model_state_pool = read_attribute(model, "state_pool")
    if model_state_pool is not None:
        return model_state_pool
    else:
        return target


def read_pool_capacity(pool: object | None) -> float | None:
    """Read decode-state pool capacity across current and future pool shapes."""
    capacity = read_number_attribute(pool, POOL_CAPACITY_ATTRIBUTE_NAMES)
    if capacity is not None and capacity > 0.0:
        return capacity
    else:
        pass
    padding_row = read_number_attribute(pool, ("padding_row",))
    if padding_row is not None and padding_row > 0.0:
        return padding_row
    else:
        pass
    return read_number_attribute(pool, ("num_rows",))


def read_pool_used(pool: object | None, capacity: float | None) -> float | None:
    """Read decode-state pool used rows across current and future pool shapes."""
    used = read_number_attribute(pool, POOL_USED_ATTRIBUTE_NAMES)
    if used is not None:
        return used
    else:
        pass
    rid_to_row = read_attribute(pool, "rid_to_row")
    if rid_to_row is not None:
        try:
            return float(len(rid_to_row))
        except Exception:
            pass
    else:
        pass
    free_rows = read_attribute(pool, "free_rows")
    if capacity is not None and free_rows is not None:
        try:
            return max(0.0, capacity - float(len(free_rows)))
        except Exception:
            return None
        else:
            pass
    else:
        return None


def record_pool_usage(
    target: object | None = None,
    *,
    dp_rank: object | None = None,
    stage_replica: object | None = None,
    used_rows: object | None = None,
    capacity_rows: object | None = None,
) -> None:
    """Record decode-state pool usage from a runner, model, or pool; never raise."""
    try:
        pool = resolve_pool_object(target)
        resolved_stage_replica = resolve_stage_replica_id(stage_replica, target, pool)
        resolved_dp_rank = dp_rank
        if resolved_dp_rank is None:
            resolved_dp_rank = os.environ.get("SGLANG_OMNI_DP_RANK")
        else:
            pass
        explicit_capacity = deploy_metrics.finite_float(capacity_rows)
        explicit_used = deploy_metrics.finite_float(used_rows)
        capacity = (
            explicit_capacity
            if explicit_capacity is not None
            else read_pool_capacity(pool)
        )
        used = (
            explicit_used
            if explicit_used is not None
            else read_pool_used(pool, capacity)
        )
        deploy_metrics.set_decode_state_pool_usage(
            resolved_dp_rank,
            used_rows=used,
            capacity_rows=capacity,
            stage_replica=resolved_stage_replica,
        )
    except Exception:
        LOGGER.debug("deploy observability pool sample failed", exc_info=True)


def attach_to_omni_metrics(
    omni_metrics: object | None = None,
    *,
    start_gpu_sampler_thread: bool = True,
) -> None:
    """Attach deployment metrics to OmniMetrics and start the GPU sampler."""
    try:
        if not deploy_metrics.DEPLOY_METRICS_USE_MULTIPROCESS:
            registry = read_attribute(omni_metrics, "registry")
            if registry is not None:
                register = read_attribute(registry, "register")
                if callable(register):
                    try:
                        register(deploy_metrics.DEPLOY_REGISTRY)
                    except Exception as exc:
                        LOGGER.debug(
                            "deploy metrics registry attachment skipped: %s", exc
                        )
                    else:
                        pass
                else:
                    pass
            else:
                pass
        else:
            pass
        if start_gpu_sampler_thread:
            gpu_sampler.start_gpu_sampler()
        else:
            pass
    except Exception:
        LOGGER.debug("deploy observability attach failed", exc_info=True)
