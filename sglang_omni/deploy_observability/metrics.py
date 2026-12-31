# SPDX-License-Identifier: Apache-2.0
"""Prometheus metrics for the deployment observability surface."""

from __future__ import annotations

import math
import os
from collections.abc import Iterator

from prometheus_client import CollectorRegistry, Counter, Gauge
from prometheus_client import values as prometheus_values
from prometheus_client.metrics_core import Metric

DEPLOY_METRIC_LABELS = ("dp_rank", "replica", "stage_replica")
GPU_METRIC_LABELS = ("dp_rank", "replica", "gpu_index")
DEFAULT_DP_RANK = "0"
DEFAULT_STAGE_REPLICA = "0"
REPLICA_ID_ENV = "DEPLOY_REPLICA_ID"
STAGE_REPLICA_ENV = "DEPLOY_STAGE_REPLICA"
REPLICA_PORT_ENV_NAMES = (
    "SGLANG_OMNI_SERVER_PORT",
    "TTS_PORT",
    "PORT",
)


def prometheus_has_multiprocess_values() -> bool:
    """Whether prometheus_client currently uses its multiprocess value backend."""
    value_class = prometheus_values.ValueClass
    return getattr(value_class, "__name__", "") != "MutexValue"


def configure_multiprocess_values() -> bool:
    """Select the multiprocess backend when PROMETHEUS_MULTIPROC_DIR is set."""
    if (
        "PROMETHEUS_MULTIPROC_DIR" in os.environ
        or "prometheus_multiproc_dir" in os.environ
    ):
        if not prometheus_has_multiprocess_values():
            prometheus_values.ValueClass = prometheus_values.MultiProcessValue()
        else:
            pass
        return prometheus_has_multiprocess_values()
    else:
        return False


DEPLOY_METRICS_USE_MULTIPROCESS = configure_multiprocess_values()
DEPLOY_REGISTRY = CollectorRegistry()

RUNNING_REQUESTS = Gauge(
    name="sglang_deploy_running_requests",
    documentation=(
        "Scheduler running requests per data-parallel rank and stage replica."
    ),
    labelnames=DEPLOY_METRIC_LABELS,
    registry=DEPLOY_REGISTRY,
    multiprocess_mode="sum",
)
QUEUE_REQUESTS = Gauge(
    name="sglang_deploy_queue_requests",
    documentation=(
        "Scheduler waiting queue length per data-parallel rank and stage replica."
    ),
    labelnames=DEPLOY_METRIC_LABELS,
    registry=DEPLOY_REGISTRY,
    multiprocess_mode="sum",
)
KV_TOKEN_USAGE_RATIO = Gauge(
    name="sglang_deploy_kv_token_usage_ratio",
    documentation=(
        "KV cache token usage ratio per data-parallel rank and stage replica."
    ),
    labelnames=DEPLOY_METRIC_LABELS,
    registry=DEPLOY_REGISTRY,
    multiprocess_mode="max",
)
DECODE_THROUGHPUT_TOKENS_PER_SEC = Gauge(
    name="sglang_deploy_decode_throughput_tokens_per_sec",
    documentation=(
        "Decode generated token throughput per data-parallel rank and stage replica."
    ),
    labelnames=DEPLOY_METRIC_LABELS,
    registry=DEPLOY_REGISTRY,
    multiprocess_mode="sum",
)
GENERATED_AUDIO_TOKENS_TOTAL = Counter(
    name="sglang_deploy_generated_audio_tokens_total",
    documentation=(
        "Generated audio tokens estimated from decode throughput per stage replica."
    ),
    labelnames=DEPLOY_METRIC_LABELS,
    registry=DEPLOY_REGISTRY,
)
KV_ADMIT_DEFERRED_TOTAL = Counter(
    name="sglang_deploy_kv_admit_deferred_total",
    documentation=(
        "Prefill admissions deferred by the KV 98% admission hold per stage replica."
    ),
    labelnames=DEPLOY_METRIC_LABELS,
    registry=DEPLOY_REGISTRY,
)
DECODE_STATE_POOL_USED = Gauge(
    name="sglang_deploy_decode_state_pool_used",
    documentation="MOSS-TTS Local decode-state pool rows in use per stage replica.",
    labelnames=DEPLOY_METRIC_LABELS,
    registry=DEPLOY_REGISTRY,
    multiprocess_mode="max",
)
DECODE_STATE_POOL_CAPACITY = Gauge(
    name="sglang_deploy_decode_state_pool_capacity",
    documentation=(
        "MOSS-TTS Local decode-state pool usable row capacity per stage replica."
    ),
    labelnames=DEPLOY_METRIC_LABELS,
    registry=DEPLOY_REGISTRY,
    multiprocess_mode="max",
)
GPU_UTILIZATION_RATIO = Gauge(
    name="sglang_deploy_gpu_utilization_ratio",
    documentation="GPU utilization ratio from the embedded NVML sampler.",
    labelnames=GPU_METRIC_LABELS,
    registry=DEPLOY_REGISTRY,
    multiprocess_mode="mostrecent",
)
GPU_MEMORY_USED_BYTES = Gauge(
    name="sglang_deploy_gpu_memory_used_bytes",
    documentation="GPU memory used in bytes from the embedded NVML sampler.",
    labelnames=GPU_METRIC_LABELS,
    registry=DEPLOY_REGISTRY,
    multiprocess_mode="mostrecent",
)
GPU_POWER_WATTS = Gauge(
    name="sglang_deploy_gpu_power_watts",
    documentation="GPU power draw in watts from the embedded NVML sampler.",
    labelnames=GPU_METRIC_LABELS,
    registry=DEPLOY_REGISTRY,
    multiprocess_mode="mostrecent",
)


def normalize_dp_rank(dp_rank: object | None) -> str:
    """Normalize a data-parallel rank label value to a non-empty string."""
    if dp_rank is None:
        return DEFAULT_DP_RANK
    else:
        pass
    text = str(dp_rank).strip()
    if text:
        return text
    else:
        return DEFAULT_DP_RANK


def resolve_replica_id(dp_rank: object | None) -> str:
    """Resolve the replica label from env, service port, or dp_rank."""
    explicit_replica = os.environ.get(REPLICA_ID_ENV)
    if explicit_replica is not None and explicit_replica.strip():
        return explicit_replica.strip()
    else:
        pass
    for env_name in REPLICA_PORT_ENV_NAMES:
        service_port = os.environ.get(env_name)
        if service_port is not None and service_port.strip():
            return service_port.strip()
        else:
            pass
    return normalize_dp_rank(dp_rank)


def normalize_stage_replica(stage_replica: object | None) -> str:
    """Normalize a stage replica label from explicit value, env, or zero."""
    if stage_replica is None:
        env_stage_replica = os.environ.get(STAGE_REPLICA_ENV)
        if env_stage_replica is not None and env_stage_replica.strip():
            return env_stage_replica.strip()
        else:
            pass
        return DEFAULT_STAGE_REPLICA
    else:
        pass
    text = str(stage_replica).strip()
    if text:
        return text
    else:
        return DEFAULT_STAGE_REPLICA


def deploy_metric_labels(
    dp_rank: object | None,
    stage_replica: object | None = None,
) -> dict[str, str]:
    """Build the core labels for one deployment process."""
    return {
        "dp_rank": normalize_dp_rank(dp_rank),
        "replica": resolve_replica_id(dp_rank),
        "stage_replica": normalize_stage_replica(stage_replica),
    }


def finite_float(value: object | None) -> float | None:
    """Convert value to a finite float, or return None when unusable."""
    if value is None:
        return None
    else:
        pass
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    else:
        if math.isfinite(number):
            return number
        else:
            return None


def set_scheduler_metrics(
    dp_rank: object | None,
    *,
    running_requests: object | None = None,
    queue_requests: object | None = None,
    kv_token_usage_ratio: object | None = None,
    decode_throughput_tokens_per_sec: object | None = None,
    stage_replica: object | None = None,
) -> None:
    """Update scheduler gauges for one data-parallel rank."""
    labels = deploy_metric_labels(dp_rank, stage_replica)
    running_value = finite_float(running_requests)
    if running_value is not None:
        RUNNING_REQUESTS.labels(**labels).set(max(0.0, running_value))
    else:
        pass
    queue_value = finite_float(queue_requests)
    if queue_value is not None:
        QUEUE_REQUESTS.labels(**labels).set(max(0.0, queue_value))
    else:
        pass
    kv_value = finite_float(kv_token_usage_ratio)
    if kv_value is not None:
        KV_TOKEN_USAGE_RATIO.labels(**labels).set(max(0.0, kv_value))
    else:
        pass
    throughput_value = finite_float(decode_throughput_tokens_per_sec)
    if throughput_value is not None:
        DECODE_THROUGHPUT_TOKENS_PER_SEC.labels(**labels).set(
            max(0.0, throughput_value)
        )
    else:
        pass


def add_generated_audio_tokens(
    dp_rank: object | None,
    amount: object | None,
    *,
    stage_replica: object | None = None,
) -> None:
    """Increment the cumulative generated audio token counter."""
    value = finite_float(amount)
    if value is not None and value > 0.0:
        GENERATED_AUDIO_TOKENS_TOTAL.labels(
            **deploy_metric_labels(dp_rank, stage_replica)
        ).inc(value)
    else:
        pass


def add_kv_admit_deferred(
    dp_rank: object | None,
    amount: object | None = 1,
    *,
    stage_replica: object | None = None,
) -> None:
    """Increment the cumulative KV admission deferral counter."""
    value = finite_float(amount)
    if value is not None and value > 0.0:
        KV_ADMIT_DEFERRED_TOTAL.labels(
            **deploy_metric_labels(dp_rank, stage_replica)
        ).inc(value)
    else:
        pass


def set_decode_state_pool_usage(
    dp_rank: object | None,
    *,
    used_rows: object | None = None,
    capacity_rows: object | None = None,
    stage_replica: object | None = None,
) -> None:
    """Update decode-state pool gauges for one data-parallel rank."""
    labels = deploy_metric_labels(dp_rank, stage_replica)
    used_value = finite_float(used_rows)
    if used_value is not None:
        DECODE_STATE_POOL_USED.labels(**labels).set(max(0.0, used_value))
    else:
        pass
    capacity_value = finite_float(capacity_rows)
    if capacity_value is not None and capacity_value > 0.0:
        DECODE_STATE_POOL_CAPACITY.labels(**labels).set(capacity_value)
    else:
        pass


def set_gpu_metrics(
    dp_rank: object | None,
    gpu_index: object | None,
    *,
    utilization_ratio: object | None = None,
    memory_used_bytes: object | None = None,
    power_watts: object | None = None,
) -> None:
    """Update GPU gauges for one device and data-parallel rank."""
    labels = {
        "dp_rank": normalize_dp_rank(dp_rank),
        "replica": resolve_replica_id(dp_rank),
        "gpu_index": normalize_dp_rank(gpu_index),
    }
    utilization_value = finite_float(utilization_ratio)
    if utilization_value is not None:
        GPU_UTILIZATION_RATIO.labels(**labels).set(max(0.0, utilization_value))
    else:
        pass
    memory_value = finite_float(memory_used_bytes)
    if memory_value is not None:
        GPU_MEMORY_USED_BYTES.labels(**labels).set(max(0.0, memory_value))
    else:
        pass
    power_value = finite_float(power_watts)
    if power_value is not None:
        GPU_POWER_WATTS.labels(**labels).set(max(0.0, power_value))
    else:
        pass


def collect_deploy_metrics() -> Iterator[Metric]:
    """Yield the deployment observability metric families."""
    yield from DEPLOY_REGISTRY.collect()
