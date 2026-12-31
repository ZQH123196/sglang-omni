# SPDX-License-Identifier: Apache-2.0
"""Offline tests for deploy_observability metrics, GPU sampler, and hooks."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml
from prometheus_client import generate_latest
from prometheus_client.parser import text_string_to_metric_families

from sglang_omni.deploy_observability import gpu_sampler, hooks, metrics

REPO_ROOT = Path(__file__).resolve().parents[3]

CORE_METRIC_NAMES = (
    "sglang_deploy_running_requests",
    "sglang_deploy_queue_requests",
    "sglang_deploy_kv_token_usage_ratio",
    "sglang_deploy_decode_throughput_tokens_per_sec",
    "sglang_deploy_generated_audio_tokens_total",
    "sglang_deploy_kv_admit_deferred_total",
    "sglang_deploy_decode_state_pool_used",
    "sglang_deploy_decode_state_pool_capacity",
)
GPU_METRIC_NAMES = (
    "sglang_deploy_gpu_utilization_ratio",
    "sglang_deploy_gpu_memory_used_bytes",
    "sglang_deploy_gpu_power_watts",
)
REPLICA_ENV_NAMES = (
    metrics.REPLICA_ID_ENV,
    *metrics.REPLICA_PORT_ENV_NAMES,
)
ISOLATED_ENV_NAMES = (
    *REPLICA_ENV_NAMES,
    metrics.STAGE_REPLICA_ENV,
)


def core_labels(dp_rank: str, stage_replica: str = "0") -> dict[str, str]:
    return {
        "dp_rank": dp_rank,
        "replica": dp_rank,
        "stage_replica": stage_replica,
    }


def replica_labels(
    replica: str,
    *,
    dp_rank: str = "0",
    stage_replica: str = "0",
) -> dict[str, str]:
    return {
        "dp_rank": dp_rank,
        "replica": replica,
        "stage_replica": stage_replica,
    }


def gpu_labels(dp_rank: str, gpu_index: str) -> dict[str, str]:
    return {
        "dp_rank": dp_rank,
        "replica": dp_rank,
        "gpu_index": gpu_index,
    }


def parse_samples(exposition: str) -> dict[str, list[object]]:
    samples: dict[str, list[object]] = {}
    for family in text_string_to_metric_families(exposition):
        for sample in family.samples:
            samples.setdefault(sample.name, []).append(sample)
    return samples


def sample_value(exposition: str, sample_name: str, labels: dict[str, str]) -> object:
    samples = parse_samples(exposition)
    for sample in samples.get(sample_name, []):
        if dict(sample.labels) == labels:
            return sample.value
    return None


def subprocess_environment(tmp_path: Path, use_multiprocess: bool) -> dict[str, str]:
    environment = dict(os.environ)
    for env_name in ISOLATED_ENV_NAMES:
        environment.pop(env_name, None)
    existing_pythonpath = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(REPO_ROOT)
    )
    if use_multiprocess:
        environment["PROMETHEUS_MULTIPROC_DIR"] = str(tmp_path)
    else:
        environment.pop("PROMETHEUS_MULTIPROC_DIR", None)
        environment.pop("prometheus_multiproc_dir", None)
    return environment


class DeployObservabilityMetricsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.original_sample_interval = hooks.SCHEDULER_SAMPLE_MIN_INTERVAL_SECONDS
        self.saved_replica_env = {
            env_name: os.environ.pop(env_name, None)
            for env_name in ISOLATED_ENV_NAMES
        }

    def tearDown(self) -> None:
        hooks.SCHEDULER_SAMPLE_MIN_INTERVAL_SECONDS = self.original_sample_interval
        gpu_sampler.stop_gpu_sampler()
        for env_name, value in self.saved_replica_env.items():
            if value is None:
                os.environ.pop(env_name, None)
            else:
                os.environ[env_name] = value

    def test_metric_names_and_labels_are_correct(self) -> None:
        dp_rank = "41"
        metrics.set_scheduler_metrics(
            dp_rank,
            running_requests=5,
            queue_requests=2,
            kv_token_usage_ratio=0.63,
            decode_throughput_tokens_per_sec=120.5,
        )
        metrics.add_generated_audio_tokens(dp_rank, 30)
        metrics.add_kv_admit_deferred(dp_rank, 2)
        metrics.set_decode_state_pool_usage(
            dp_rank, used_rows=9, capacity_rows=16
        )
        metrics.set_gpu_metrics(
            dp_rank,
            "0",
            utilization_ratio=0.42,
            memory_used_bytes=1024,
            power_watts=150,
        )
        exposition = generate_latest(metrics.DEPLOY_REGISTRY).decode()
        parsed = parse_samples(exposition)
        for name in CORE_METRIC_NAMES:
            self.assertIn(name, parsed, name)
            labels = [dict(sample.labels) for sample in parsed[name]]
            self.assertTrue(
                any(label_set.get("dp_rank") == dp_rank for label_set in labels),
                name,
            )
            for label_set in labels:
                self.assertEqual(
                    set(label_set),
                    {"dp_rank", "replica", "stage_replica"},
                    name,
                )
                self.assertEqual(label_set["stage_replica"], "0", name)
        for name in GPU_METRIC_NAMES:
            self.assertIn(name, parsed, name)
            matches = [
                sample
                for sample in parsed[name]
                if dict(sample.labels)
                == gpu_labels(dp_rank, "0")
            ]
            self.assertEqual(len(matches), 1, name)
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_running_requests",
                core_labels(dp_rank),
            ),
            5.0,
        )
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_generated_audio_tokens_total",
                core_labels(dp_rank),
            ),
            30.0,
        )
        for label_set in [
            dict(sample.labels) for sample in parsed[CORE_METRIC_NAMES[0]]
        ]:
            self.assertEqual(label_set["replica"], dp_rank)

    def test_replica_label_separates_same_dp_rank_processes(self) -> None:
        self.assertEqual(metrics.resolve_replica_id("0"), "0")
        with patch.dict(
            os.environ,
            {
                metrics.REPLICA_ID_ENV: "replica-a",
                "SGLANG_OMNI_SERVER_PORT": "8000",
            },
        ):
            self.assertEqual(metrics.resolve_replica_id("0"), "replica-a")
            metrics.set_scheduler_metrics(
                "0", running_requests=1, kv_token_usage_ratio=0.2
            )
        with patch.dict(os.environ, {metrics.REPLICA_ID_ENV: "replica-b"}):
            metrics.set_scheduler_metrics(
                "0", running_requests=2, kv_token_usage_ratio=0.8
            )
        with patch.dict(os.environ, {"SGLANG_OMNI_SERVER_PORT": "8001"}):
            self.assertEqual(metrics.resolve_replica_id("0"), "8001")
            metrics.set_scheduler_metrics(
                "0", running_requests=3, kv_token_usage_ratio=0.3
            )
        with patch.dict(os.environ, {"TTS_PORT": "8002"}):
            self.assertEqual(metrics.resolve_replica_id("0"), "8002")
        exposition = generate_latest(metrics.DEPLOY_REGISTRY).decode()
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_running_requests",
                replica_labels("replica-a"),
            ),
            1.0,
        )
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_running_requests",
                replica_labels("replica-b"),
            ),
            2.0,
        )
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_kv_token_usage_ratio",
                replica_labels("replica-a"),
            ),
            0.2,
        )
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_kv_token_usage_ratio",
                replica_labels("replica-b"),
            ),
            0.8,
        )
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_running_requests",
                replica_labels("8001"),
            ),
            3.0,
        )
        self.assertIsNone(
            sample_value(
                exposition,
                "sglang_deploy_running_requests",
                replica_labels("0"),
            )
        )

    def test_stage_replica_label_separates_dp2_stage_processes(self) -> None:
        hooks.SCHEDULER_SAMPLE_MIN_INTERVAL_SECONDS = 0.0
        with patch.dict(os.environ, {"SGLANG_OMNI_SERVER_PORT": "8000"}):
            for replica_index, running_requests, kv_ratio in (
                ("0", 4, 0.3),
                ("1", 7, 0.8),
            ):
                scheduler = SimpleNamespace(
                    attn_dp_rank=0,
                    server_args=SimpleNamespace(
                        extra_metric_labels={
                            "stage": "tts_engine",
                            "stage_replica": replica_index,
                        }
                    ),
                    running_batch=SimpleNamespace(
                        reqs=list(range(running_requests))
                    ),
                    waiting_queue=[],
                )
                hooks.record_scheduler_sample(
                    scheduler,
                    kv_token_usage_ratio=kv_ratio,
                    force=True,
                )
        with patch.dict(os.environ, {"SGLANG_OMNI_SERVER_PORT": "8000"}):
            for replica_index, used_rows in (("0", 1), ("1", 3)):
                runner = SimpleNamespace(
                    tp_worker=SimpleNamespace(
                        server_args=SimpleNamespace(
                            extra_metric_labels={
                                "stage": "tts_engine",
                                "stage_replica": replica_index,
                            }
                        )
                    ),
                    model=SimpleNamespace(
                        state_pool=SimpleNamespace(
                            capacity_rows=1024,
                            used_rows=used_rows,
                        )
                    ),
                )
                hooks.record_pool_usage(runner)
        exposition = generate_latest(metrics.DEPLOY_REGISTRY).decode()
        labels_r0 = replica_labels("8000", stage_replica="0")
        labels_r1 = replica_labels("8000", stage_replica="1")
        self.assertEqual(
            sample_value(
                exposition, "sglang_deploy_running_requests", labels_r0
            ),
            4.0,
        )
        self.assertEqual(
            sample_value(
                exposition, "sglang_deploy_running_requests", labels_r1
            ),
            7.0,
        )
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_kv_token_usage_ratio",
                labels_r0,
            ),
            0.3,
        )
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_kv_token_usage_ratio",
                labels_r1,
            ),
            0.8,
        )
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_decode_state_pool_used",
                labels_r0,
            ),
            1.0,
        )
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_decode_state_pool_used",
                labels_r1,
            ),
            3.0,
        )
        parsed = parse_samples(exposition)
        running_total = sum(
            sample.value
            for sample in parsed["sglang_deploy_running_requests"]
            if sample.labels.get("replica") == "8000"
        )
        self.assertEqual(running_total, 11.0)
        with patch.dict(os.environ, {metrics.STAGE_REPLICA_ENV: "7"}):
            self.assertEqual(metrics.normalize_stage_replica(None), "7")
            self.assertEqual(metrics.normalize_stage_replica("1"), "1")
        self.assertEqual(metrics.normalize_stage_replica(None), "0")

    def test_scheduler_hook_extracts_live_scheduler_state(self) -> None:
        hooks.SCHEDULER_SAMPLE_MIN_INTERVAL_SECONDS = 0.0
        dp_rank = "31"
        reporter = SimpleNamespace(
            current_scheduler_metrics_enabled=True,
            is_stats_logging_rank=True,
            stats=SimpleNamespace(gen_throughput=50.0, token_usage=0.4),
            last_gen_throughput=55.0,
        )
        pool_stats = SimpleNamespace(get_max_pool_usage=lambda: 0.72)
        observer = SimpleNamespace(get_pool_stats=lambda: pool_stats)
        scheduler = SimpleNamespace(
            attn_dp_rank=dp_rank,
            metrics_reporter=reporter,
            pool_stats_observer=observer,
            running_batch=SimpleNamespace(reqs=[1, 2, 3]),
            waiting_queue=[1],
            is_kv_admission_paused=True,
        )
        hooks.record_scheduler_sample(scheduler)
        exposition = generate_latest(metrics.DEPLOY_REGISTRY).decode()
        self.assertEqual(
            sample_value(
                exposition, "sglang_deploy_running_requests", core_labels(dp_rank)
            ),
            3.0,
        )
        self.assertEqual(
            sample_value(
                exposition, "sglang_deploy_queue_requests", core_labels(dp_rank)
            ),
            1.0,
        )
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_kv_token_usage_ratio",
                core_labels(dp_rank),
            ),
            0.72,
        )
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_decode_throughput_tokens_per_sec",
                core_labels(dp_rank),
            ),
            50.0,
        )
        self.assertGreaterEqual(
            sample_value(
                exposition,
                "sglang_deploy_kv_admit_deferred_total",
                core_labels(dp_rank),
            ),
            1.0,
        )
        time.sleep(0.01)
        hooks.record_scheduler_sample(scheduler)
        exposition = generate_latest(metrics.DEPLOY_REGISTRY).decode()
        self.assertGreater(
            sample_value(
                exposition,
                "sglang_deploy_generated_audio_tokens_total",
                core_labels(dp_rank),
            ),
            0.0,
        )

    def test_scheduler_hook_skips_non_logging_rank(self) -> None:
        hooks.SCHEDULER_SAMPLE_MIN_INTERVAL_SECONDS = 0.0
        dp_rank = "32"
        reporter = SimpleNamespace(
            current_scheduler_metrics_enabled=False,
            is_stats_logging_rank=False,
            stats=SimpleNamespace(gen_throughput=10.0),
        )
        scheduler = SimpleNamespace(
            attn_dp_rank=dp_rank,
            metrics_reporter=reporter,
            running_batch=SimpleNamespace(reqs=[1]),
            waiting_queue=[],
        )
        hooks.record_scheduler_sample(scheduler)
        exposition = generate_latest(metrics.DEPLOY_REGISTRY).decode()
        self.assertIsNone(
            sample_value(
                exposition, "sglang_deploy_running_requests", core_labels(dp_rank)
            )
        )

    def test_pool_hook_supports_current_and_future_pool_shapes(self) -> None:
        class CurrentPool:
            padding_row = 5
            num_rows = 6
            free_rows = [1, 2, 3]
            rid_to_row = {"a": 0, "b": 4}

        class FuturePool:
            capacity_rows = 512
            used_rows = 128

        class Runner:
            model = SimpleNamespace(state_pool=CurrentPool())

        hooks.record_pool_usage(CurrentPool(), dp_rank="21")
        hooks.record_pool_usage(FuturePool(), dp_rank="22")
        hooks.record_pool_usage(Runner(), dp_rank="23")
        exposition = generate_latest(metrics.DEPLOY_REGISTRY).decode()
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_decode_state_pool_used",
                core_labels("21"),
            ),
            2.0,
        )
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_decode_state_pool_capacity",
                core_labels("21"),
            ),
            5.0,
        )
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_decode_state_pool_used",
                core_labels("22"),
            ),
            128.0,
        )
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_decode_state_pool_capacity",
                core_labels("22"),
            ),
            512.0,
        )
        self.assertEqual(
            sample_value(
                exposition,
                "sglang_deploy_decode_state_pool_used",
                core_labels("23"),
            ),
            2.0,
        )

    def test_hooks_never_raise_on_broken_objects(self) -> None:
        class RaisingObject:
            @property
            def running_batch(self) -> object:
                raise RuntimeError("broken scheduler")

            @property
            def waiting_queue(self) -> object:
                raise RuntimeError("broken queue")

            @property
            def metrics_reporter(self) -> object:
                raise RuntimeError("broken reporter")

            @property
            def pool_stats_observer(self) -> object:
                raise RuntimeError("broken observer")

            @property
            def state_pool(self) -> object:
                raise RuntimeError("broken pool")

            @property
            def model(self) -> object:
                raise RuntimeError("broken model")

        broken = RaisingObject()
        hooks.record_scheduler_sample(broken, force=True)
        hooks.record_pool_usage(broken)
        hooks.record_pool_usage(None)
        hooks.attach_to_omni_metrics(None, start_gpu_sampler_thread=False)
        hooks.attach_to_omni_metrics(object(), start_gpu_sampler_thread=False)
        hooks.record_scheduler_sample(
            None,
            dp_rank="44",
            running_requests="not-a-number",
            queue_requests=None,
            kv_token_usage_ratio=float("nan"),
            decode_throughput_tokens_per_sec=float("inf"),
            generated_audio_tokens_delta=-5,
            kv_admit_deferred_delta="bad",
        )

    def test_gpu_sampler_degrades_without_pynvml(self) -> None:
        original_loader = gpu_sampler.load_pynvml
        original_warning = gpu_sampler.GPU_SAMPLER_WARNING_EMITTED
        try:
            gpu_sampler.load_pynvml = lambda: None
            gpu_sampler.GPU_SAMPLER_WARNING_EMITTED = False
            self.assertFalse(gpu_sampler.sample_gpu_metrics())
            stop_event = threading.Event()
            self.assertIsNone(
                gpu_sampler.gpu_sampler_loop(stop_event, 0.01, "50")
            )
            started = gpu_sampler.start_gpu_sampler(
                interval_seconds=0.01, dp_rank="50"
            )
            self.assertTrue(started)
            gpu_sampler.stop_gpu_sampler()
        finally:
            gpu_sampler.load_pynvml = original_loader
            gpu_sampler.GPU_SAMPLER_WARNING_EMITTED = original_warning

    def test_gpu_sampler_exposes_three_metrics(self) -> None:
        class FakeUtilization:
            gpu = 37

        class FakeMemory:
            used = 123456789

        class FakeNvml:
            def nvmlInit(self) -> None:
                return None

            def nvmlShutdown(self) -> None:
                return None

            def nvmlDeviceGetCount(self) -> int:
                return 1

            def nvmlDeviceGetHandleByIndex(self, index: int) -> object:
                return index

            def nvmlDeviceGetUtilizationRates(self, handle: object) -> object:
                return FakeUtilization()

            def nvmlDeviceGetMemoryInfo(self, handle: object) -> object:
                return FakeMemory()

            def nvmlDeviceGetPowerUsage(self, handle: object) -> float:
                return 155000.0

        self.assertTrue(
            gpu_sampler.sample_gpu_metrics(FakeNvml(), dp_rank="51")
        )
        exposition = generate_latest(metrics.DEPLOY_REGISTRY).decode()
        labels = gpu_labels("51", "0")
        self.assertEqual(
            sample_value(
                exposition, "sglang_deploy_gpu_utilization_ratio", labels
            ),
            0.37,
        )
        self.assertEqual(
            sample_value(
                exposition, "sglang_deploy_gpu_memory_used_bytes", labels
            ),
            123456789.0,
        )
        self.assertEqual(
            sample_value(exposition, "sglang_deploy_gpu_power_watts", labels),
            155.0,
        )


class DeployObservabilityExportTest(unittest.TestCase):
    def test_single_process_metrics_export_is_parseable(self) -> None:
        with (
            self.subTest(process="single"),
            tempfile.TemporaryDirectory() as raw_directory,
        ):
            tmp_path = Path(raw_directory)
            environment = subprocess_environment(tmp_path, False)
            script = """
from types import SimpleNamespace
from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.parser import text_string_to_metric_families
from sglang_omni.deploy_observability import (
    attach_to_omni_metrics,
    record_scheduler_sample,
)

class FakeOmniMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.registry.register(self)
    def collect(self):
        return iter(())

omni_metrics = FakeOmniMetrics()
attach_to_omni_metrics(omni_metrics, start_gpu_sampler_thread=False)
record_scheduler_sample(
    None,
    dp_rank="3",
    running_requests=7,
    queue_requests=2,
    kv_token_usage_ratio=0.64,
    decode_throughput_tokens_per_sec=123.5,
    generated_audio_tokens_delta=10,
    kv_admit_deferred_delta=1,
)
text = generate_latest(omni_metrics.registry).decode()
families = list(text_string_to_metric_families(text))
names = {family.name for family in families}
samples = {
    sample.name: sample.value
    for family in families
    for sample in family.samples
    if dict(sample.labels) == {
        "dp_rank": "3",
        "replica": "3",
        "stage_replica": "0",
    }
}
assert "sglang_deploy_running_requests" in names, names
assert samples["sglang_deploy_running_requests"] == 7.0, samples
assert samples["sglang_deploy_queue_requests"] == 2.0, samples
assert samples["sglang_deploy_kv_token_usage_ratio"] == 0.64, samples
assert samples["sglang_deploy_generated_audio_tokens_total"] == 10.0, samples
assert samples["sglang_deploy_kv_admit_deferred_total"] == 1.0, samples
print("SINGLE_OK")
"""
            result = subprocess.run(
                [sys.executable, "-c", script],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
                env=environment,
            )
            self.assertIn("SINGLE_OK", result.stdout)

    def test_multiprocess_metrics_export_is_parseable_and_aggregated(self) -> None:
        with (
            self.subTest(process="multiprocess"),
            tempfile.TemporaryDirectory() as raw_directory,
        ):
            tmp_path = Path(raw_directory) / "multiproc"
            tmp_path.mkdir(parents=True, exist_ok=True)
            environment = subprocess_environment(tmp_path, True)
            writer_script = """
import sys
from prometheus_client import CollectorRegistry
from sglang_omni.deploy_observability import (
    attach_to_omni_metrics,
    record_scheduler_sample,
)

running = float(sys.argv[1])
kv_ratio = float(sys.argv[2])
tokens = float(sys.argv[3])

class FakeOmniMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.registry.register(self)
    def collect(self):
        return iter(())

omni_metrics = FakeOmniMetrics()
attach_to_omni_metrics(omni_metrics, start_gpu_sampler_thread=False)
record_scheduler_sample(
    None,
    dp_rank="5",
    running_requests=running,
    queue_requests=1,
    kv_token_usage_ratio=kv_ratio,
    generated_audio_tokens_delta=tokens,
)
print("WRITER_OK")
"""
            for arguments in (("4", "0.60", "10"), ("4", "0.70", "15")):
                result = subprocess.run(
                    [sys.executable, "-c", writer_script, *arguments],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    env=environment,
                )
                self.assertIn("WRITER_OK", result.stdout)
            reader_script = """
from prometheus_client import CollectorRegistry, generate_latest, multiprocess
from prometheus_client.parser import text_string_to_metric_families
registry = CollectorRegistry()
multiprocess.MultiProcessCollector(registry)
text = generate_latest(registry).decode()
samples = {}
for family in text_string_to_metric_families(text):
    for sample in family.samples:
        if dict(sample.labels) == {
            "dp_rank": "5",
            "replica": "5",
            "stage_replica": "0",
        }:
            samples[sample.name] = sample.value
assert samples["sglang_deploy_running_requests"] == 8.0, samples
assert samples["sglang_deploy_queue_requests"] == 2.0, samples
assert samples["sglang_deploy_kv_token_usage_ratio"] == 0.7, samples
assert samples["sglang_deploy_generated_audio_tokens_total"] == 25.0, samples
print("MULTI_OK")
"""
            result = subprocess.run(
                [sys.executable, "-c", reader_script],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
                env=environment,
            )
            self.assertIn("MULTI_OK", result.stdout)


    def test_multiprocess_dp2_stage_replicas_stay_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            tmp_path = Path(raw_directory) / "multiproc"
            tmp_path.mkdir(parents=True, exist_ok=True)
            environment = subprocess_environment(tmp_path, True)
            environment["SGLANG_OMNI_SERVER_PORT"] = "8000"
            writer_script = """
import sys
from types import SimpleNamespace
from prometheus_client import CollectorRegistry
from sglang_omni.deploy_observability import (
    attach_to_omni_metrics,
    record_scheduler_sample,
)

stage_replica = sys.argv[1]
running = float(sys.argv[2])
kv_ratio = float(sys.argv[3])
tokens = float(sys.argv[4])

class FakeOmniMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.registry.register(self)
    def collect(self):
        return iter(())

omni_metrics = FakeOmniMetrics()
attach_to_omni_metrics(omni_metrics, start_gpu_sampler_thread=False)
scheduler = SimpleNamespace(
    attn_dp_rank=0,
    server_args=SimpleNamespace(
        extra_metric_labels={
            "stage": "tts_engine",
            "stage_replica": stage_replica,
        }
    ),
)
record_scheduler_sample(
    scheduler,
    running_requests=running,
    queue_requests=1,
    kv_token_usage_ratio=kv_ratio,
    generated_audio_tokens_delta=tokens,
    force=True,
)
print("WRITER_OK")
"""
            for arguments in (
                ("0", "4", "0.60", "10"),
                ("1", "7", "0.70", "15"),
            ):
                result = subprocess.run(
                    [sys.executable, "-c", writer_script, *arguments],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    env=environment,
                )
                self.assertIn("WRITER_OK", result.stdout)
            reader_script = """
from prometheus_client import CollectorRegistry, generate_latest, multiprocess
from prometheus_client.parser import text_string_to_metric_families
registry = CollectorRegistry()
multiprocess.MultiProcessCollector(registry)
text = generate_latest(registry).decode()
samples = {}
for family in text_string_to_metric_families(text):
    for sample in family.samples:
        labels = dict(sample.labels)
        if labels.get("dp_rank") == "0" and labels.get("replica") == "8000":
            samples[(sample.name, labels["stage_replica"])] = sample.value
assert samples[("sglang_deploy_running_requests", "0")] == 4.0, samples
assert samples[("sglang_deploy_running_requests", "1")] == 7.0, samples
assert samples[("sglang_deploy_kv_token_usage_ratio", "0")] == 0.6, samples
assert samples[("sglang_deploy_kv_token_usage_ratio", "1")] == 0.7, samples
assert samples[("sglang_deploy_generated_audio_tokens_total", "0")] == 10.0, samples
assert samples[("sglang_deploy_generated_audio_tokens_total", "1")] == 15.0, samples
assert samples[("sglang_deploy_running_requests", "0")] + samples[("sglang_deploy_running_requests", "1")] == 11.0, samples
print("MULTI_DP2_OK")
"""
            result = subprocess.run(
                [sys.executable, "-c", reader_script],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
                env=environment,
            )
            self.assertIn("MULTI_DP2_OK", result.stdout)


class ObservabilityManifestTest(unittest.TestCase):
    def load_manifest(self) -> dict:
        manifest_path = REPO_ROOT / "observability.yaml"
        with manifest_path.open(encoding="utf-8") as handle:
            return yaml.safe_load(handle)

    def test_alert_rules_are_unique_and_reference_defined_metrics(self) -> None:
        manifest = self.load_manifest()
        metric_names = set(CORE_METRIC_NAMES) | set(GPU_METRIC_NAMES)
        for entry in manifest["keyMetrics"]:
            self.assertIn(entry["name"], metric_names)
        alerts = manifest["alerts"]
        self.assertIsInstance(alerts, list)
        seen_ids: set[str] = set()
        for alert in alerts:
            self.assertNotIn(alert["id"], seen_ids)
            seen_ids.add(alert["id"])
            self.assertIn(alert["severity"], {"warning", "critical"})
            self.assertRegex(alert["for"], r"^[1-9][0-9]*[smh]$")
            expr = alert["expr"]
            self.assertIsInstance(expr, str)
            self.assertEqual(expr.count("("), expr.count(")"), alert["id"])
            referenced = set(re.findall(r"sglang_deploy_[a-z0-9_]+", expr))
            self.assertTrue(referenced, alert["id"])
            self.assertLessEqual(referenced, metric_names, alert["id"])
            self.assertTrue(alert["summary"], alert["id"])

    def test_early_supply_underutilized_warning_rule(self) -> None:
        manifest = self.load_manifest()
        alert_id = "sglang_deploy_supply_underutilized_early_warning"
        alerts = [
            alert for alert in manifest["alerts"] if alert["id"] == alert_id
        ]
        self.assertEqual(len(alerts), 1)
        alert = alerts[0]
        self.assertEqual(alert["severity"], "warning")
        self.assertEqual(alert["for"], "3m")
        expected_expr = (
            "(avg(sglang_deploy_kv_token_usage_ratio) < 0.70 or "
            "(sum(sglang_deploy_queue_requests) == 0 and "
            "avg(sglang_deploy_kv_token_usage_ratio) < 0.75)) and "
            "sum(sglang_deploy_running_requests) > 0"
        )
        self.assertEqual(" ".join(alert["expr"].split()), expected_expr)
        summary = alert["summary"]
        self.assertIn("有运行请求", summary)
        self.assertIn("队列为空", summary)
        self.assertIn("0.75", summary)
        self.assertIn("0.70", summary)


if __name__ == "__main__":
    unittest.main()
