# SPDX-License-Identifier: Apache-2.0
"""Behavior tests for the live KV token usage admission gate.

When KV token usage reaches the configured threshold, the prefill admission
point returns an empty plan so waiting requests stay in the waiting queue
while running requests finish and release KV. With no running requests the
gate always steps aside, so stale usage cannot deadlock the stage.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest import mock

import pytest

pytest.importorskip("sglang")

from sglang.srt.managers.schedule_batch import NextBatchPlan  # noqa: E402

from sglang_omni.config.manager import ConfigManager  # noqa: E402
from sglang_omni.config.runtime import resolve_stage_factory_args  # noqa: E402
from sglang_omni.models.moss_tts_local.config import (  # noqa: E402
    MossTTSLocalPipelineConfig,
)
from sglang_omni.models.moss_tts_local.engine_builder import (  # noqa: E402
    MossTtsLocalEngineBuilder,
)
from sglang_omni.scheduling import omni_scheduler  # noqa: E402
from sglang_omni.scheduling.omni_scheduler import (  # noqa: E402
    KV_ADMISSION_TOKEN_USAGE_THRESHOLD_ENV,
    OmniScheduler,
    resolve_kv_admission_token_usage_threshold,
)

UPSTREAM_BATCH = object()


def make_running_batch(running_request_count: int) -> SimpleNamespace:
    return SimpleNamespace(
        is_empty=lambda: running_request_count == 0,
        reqs=[
            SimpleNamespace(rid=f"running-{index}", finished=lambda: False)
            for index in range(running_request_count)
        ],
    )


class StubScheduler:
    """The attribute surface the prefill admission gate touches."""

    enable_plain_fallback = False
    mixed_prefill_decode = False
    prefill_coalesce_requests = 0
    is_mixed_chunk = False
    dllm_config = None
    get_new_batch_prefill = OmniScheduler.get_new_batch_prefill
    get_coalesced_batch_prefill = OmniScheduler.get_coalesced_batch_prefill
    kv_admission_blocks_prefill = OmniScheduler.kv_admission_blocks_prefill
    prefill_coalesce_waiting_requests = (
        OmniScheduler.prefill_coalesce_waiting_requests
    )
    align_mixed_prefill_plan = OmniScheduler.align_mixed_prefill_plan
    pending_batches = OmniScheduler.pending_batches

    def __init__(
        self,
        *,
        threshold: float | None,
        kv_token_usage: float,
        running_request_count: int,
        waiting_request_count: int = 1,
    ) -> None:
        self.kv_admission_token_usage_threshold = threshold
        self.is_kv_admission_paused = False
        self.last_kv_admission_observer_warning_time_s = float("-inf")
        self._prefill_decode_interval_remaining = (  # noqa: leading-underscore  # production name
            0
        )
        self.chunked_req = None
        self.decode_path = "spec"
        self.decode_batch_states = None
        self.previous_pending_decode = None
        self.async_pending = None
        self.result_queue = ()
        self.kv_token_usage = kv_token_usage
        self.waiting_queue = [
            SimpleNamespace(rid=f"waiting-{index}")
            for index in range(waiting_request_count)
        ]
        self.running_batch = make_running_batch(running_request_count)
        self.pool_stats_observer = SimpleNamespace(
            get_pool_stats=lambda: SimpleNamespace(
                get_max_pool_usage=lambda: self.kv_token_usage
            )
        )


@pytest.fixture()
def upstream():
    def admit(scheduler: StubScheduler, running_batch: SimpleNamespace):
        return NextBatchPlan(batch_to_run=UPSTREAM_BATCH, running_batch=running_batch)

    with mock.patch.object(
        omni_scheduler._Upstream,  # noqa: leading-underscore  # production name
        "get_new_batch_prefill",
        autospec=True,
        side_effect=admit,
    ) as patched:
        yield patched


def test_below_threshold_admits_prefill(upstream: mock.MagicMock) -> None:
    scheduler = StubScheduler(
        threshold=0.98,
        kv_token_usage=0.979,
        running_request_count=2,
    )

    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)

    assert plan.batch_to_run is UPSTREAM_BATCH
    assert upstream.call_count == 1
    assert len(scheduler.waiting_queue) == 1


def test_at_threshold_pauses_and_keeps_waiting_requests_queued(
    upstream: mock.MagicMock,
) -> None:
    scheduler = StubScheduler(
        threshold=0.98,
        kv_token_usage=0.98,
        running_request_count=2,
        waiting_request_count=3,
    )
    waiting_before = list(scheduler.waiting_queue)
    running_before = list(scheduler.running_batch.reqs)

    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)

    assert plan.batch_to_run is None
    assert plan.running_batch is scheduler.running_batch
    assert upstream.call_count == 0
    assert scheduler.is_kv_admission_paused is True
    assert scheduler.waiting_queue == waiting_before
    assert scheduler.running_batch.reqs == running_before
    assert OmniScheduler.is_prefill_expected(scheduler) is False

    plan_again = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert plan_again.batch_to_run is None
    assert scheduler.waiting_queue == waiting_before


def test_usage_drop_resumes_admission(upstream: mock.MagicMock) -> None:
    scheduler = StubScheduler(
        threshold=0.98,
        kv_token_usage=0.99,
        running_request_count=2,
    )
    assert scheduler.get_new_batch_prefill(scheduler.running_batch).batch_to_run is None

    scheduler.kv_token_usage = 0.95
    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)

    assert plan.batch_to_run is UPSTREAM_BATCH
    assert upstream.call_count == 1


def test_zero_running_requests_admit_even_at_full_kv(
    upstream: mock.MagicMock,
) -> None:
    scheduler = StubScheduler(
        threshold=0.98,
        kv_token_usage=1.0,
        running_request_count=0,
    )

    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)

    assert plan.batch_to_run is UPSTREAM_BATCH
    assert upstream.call_count == 1


def test_chunked_prefill_in_flight_bypasses_gate(upstream: mock.MagicMock) -> None:
    """The chunk must resume; upstream may admit waiters in that same pass."""
    scheduler = StubScheduler(
        threshold=0.98,
        kv_token_usage=0.99,
        running_request_count=2,
    )
    scheduler.chunked_req = object()

    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)

    assert plan.batch_to_run is UPSTREAM_BATCH
    assert upstream.call_count == 1


@pytest.mark.parametrize(
    "configured_threshold",
    [None, 1.0],
    ids=["none", "one"],
)
def test_disabled_thresholds_never_pause(
    upstream: mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    configured_threshold: float | None,
) -> None:
    monkeypatch.delenv(KV_ADMISSION_TOKEN_USAGE_THRESHOLD_ENV, raising=False)
    scheduler = StubScheduler(
        threshold=resolve_kv_admission_token_usage_threshold(configured_threshold),
        kv_token_usage=1.0,
        running_request_count=2,
    )

    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)

    assert plan.batch_to_run is UPSTREAM_BATCH
    assert upstream.call_count == 1


def test_other_decode_path_running_requests_prevent_force_admit(
    upstream: mock.MagicMock,
) -> None:
    scheduler = StubScheduler(
        threshold=0.98,
        kv_token_usage=0.99,
        running_request_count=0,
    )
    scheduler.enable_plain_fallback = True
    scheduler.decode_batch_states = {
        "plain": SimpleNamespace(
            running_batch=make_running_batch(1),
            last_batch=None,
            chunked_reqs=(),
        ),
        "spec": SimpleNamespace(
            running_batch=make_running_batch(0),
            last_batch=None,
            chunked_reqs=(),
        ),
    }
    scheduler.decode_path = "spec"

    assert scheduler.kv_admission_blocks_prefill(scheduler.running_batch) is True
    assert scheduler.is_kv_admission_paused is True


def test_finished_pending_requests_do_not_block_force_admit(
    upstream: mock.MagicMock,
) -> None:
    scheduler = StubScheduler(
        threshold=0.98,
        kv_token_usage=0.99,
        running_request_count=0,
    )
    scheduler.previous_pending_decode = SimpleNamespace(
        batch=SimpleNamespace(
            reqs=[SimpleNamespace(rid="finished", finished=lambda: True)]
        )
    )

    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)

    assert plan.batch_to_run is UPSTREAM_BATCH
    assert upstream.call_count == 1


def test_observer_missing_does_not_block_or_log_every_step(
    upstream: mock.MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    scheduler = StubScheduler(
        threshold=0.98,
        kv_token_usage=0.99,
        running_request_count=2,
    )
    scheduler.pool_stats_observer = SimpleNamespace(get_pool_stats=lambda: None)

    with caplog.at_level(logging.WARNING, logger=omni_scheduler.__name__):
        first_plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
        second_plan = scheduler.get_new_batch_prefill(scheduler.running_batch)

    assert first_plan.batch_to_run is UPSTREAM_BATCH
    assert second_plan.batch_to_run is UPSTREAM_BATCH
    assert upstream.call_count == 2
    assert scheduler.is_kv_admission_paused is False
    unavailable_warnings = [
        record
        for record in caplog.records
        if "KV pool usage unavailable" in record.getMessage()
    ]
    assert len(unavailable_warnings) == 1


def test_observer_exception_clears_pause_and_limits_warning(
    upstream: mock.MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    scheduler = StubScheduler(
        threshold=0.98,
        kv_token_usage=0.99,
        running_request_count=2,
    )
    assert scheduler.get_new_batch_prefill(scheduler.running_batch).batch_to_run is None
    assert scheduler.is_kv_admission_paused is True

    def fail_observer():
        raise RuntimeError("observer down")

    scheduler.pool_stats_observer = SimpleNamespace(get_pool_stats=fail_observer)
    with caplog.at_level(logging.WARNING, logger=omni_scheduler.__name__):
        first_plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
        second_plan = scheduler.get_new_batch_prefill(scheduler.running_batch)

    assert first_plan.batch_to_run is UPSTREAM_BATCH
    assert second_plan.batch_to_run is UPSTREAM_BATCH
    assert scheduler.is_kv_admission_paused is False
    unavailable_warnings = [
        record
        for record in caplog.records
        if "KV pool usage unavailable" in record.getMessage()
    ]
    assert len(unavailable_warnings) == 1
    assert "RuntimeError: observer down" in unavailable_warnings[0].getMessage()


def test_non_finite_observer_usage_does_not_block(upstream: mock.MagicMock) -> None:
    scheduler = StubScheduler(
        threshold=0.98,
        kv_token_usage=float("nan"),
        running_request_count=2,
    )

    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)

    assert plan.batch_to_run is UPSTREAM_BATCH
    assert upstream.call_count == 1
    assert scheduler.is_kv_admission_paused is False


def test_pause_state_clears_when_waiting_queue_empties(
    upstream: mock.MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    scheduler = StubScheduler(
        threshold=0.98,
        kv_token_usage=0.99,
        running_request_count=2,
    )
    assert scheduler.kv_admission_blocks_prefill(scheduler.running_batch) is True
    assert scheduler.is_kv_admission_paused is True

    waiting_requests = scheduler.waiting_queue
    scheduler.waiting_queue = []
    with caplog.at_level(logging.INFO, logger=omni_scheduler.__name__):
        assert scheduler.kv_admission_blocks_prefill(scheduler.running_batch) is False
    assert scheduler.is_kv_admission_paused is False
    assert any(
        "waiting queue empty" in record.getMessage() for record in caplog.records
    )

    scheduler.waiting_queue = waiting_requests
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=omni_scheduler.__name__):
        assert scheduler.kv_admission_blocks_prefill(scheduler.running_batch) is True
    assert any(
        "KV admission paused" in record.getMessage() for record in caplog.records
    )


def test_custom_threshold_controls_pause(upstream: mock.MagicMock) -> None:
    scheduler = StubScheduler(
        threshold=0.8,
        kv_token_usage=0.81,
        running_request_count=2,
    )
    assert scheduler.get_new_batch_prefill(scheduler.running_batch).batch_to_run is None

    scheduler.kv_token_usage = 0.79
    assert (
        scheduler.get_new_batch_prefill(scheduler.running_batch).batch_to_run
        is UPSTREAM_BATCH
    )


@pytest.mark.parametrize(
    ("configured_threshold", "env_value", "expected_threshold"),
    [
        (None, None, None),
        (0.98, None, 0.98),
        (1.0, None, None),
        (0.98, "0.85", 0.85),
        (0.98, "1.0", None),
        (0.98, "none", None),
        (0.98, "off", None),
        (0.5, "", 0.5),
    ],
)
def test_resolve_threshold_defaults_and_env_override(
    monkeypatch: pytest.MonkeyPatch,
    configured_threshold: float | None,
    env_value: str | None,
    expected_threshold: float | None,
) -> None:
    if env_value is None:
        monkeypatch.delenv(KV_ADMISSION_TOKEN_USAGE_THRESHOLD_ENV, raising=False)
    else:
        monkeypatch.setenv(KV_ADMISSION_TOKEN_USAGE_THRESHOLD_ENV, env_value)

    assert (
        resolve_kv_admission_token_usage_threshold(configured_threshold)
        == expected_threshold
    )


@pytest.mark.parametrize("env_value", ["0", "-0.1", "1.5", "not-a-number"])
def test_resolve_threshold_rejects_invalid_env_value(
    monkeypatch: pytest.MonkeyPatch, env_value: str
) -> None:
    monkeypatch.setenv(KV_ADMISSION_TOKEN_USAGE_THRESHOLD_ENV, env_value)

    with pytest.raises(ValueError, match="must be a fraction"):
        resolve_kv_admission_token_usage_threshold(0.98)


def test_moss_tts_local_config_wires_kv_admission_threshold() -> None:
    config = MossTTSLocalPipelineConfig(model_path="dummy")
    merged = ConfigManager(config).merge_config(
        [("tts_engine.factory.kv_admission_token_usage_threshold", "0.85")]
    )

    args = resolve_stage_factory_args(merged.stage_named("tts_engine"), merged)

    assert args["kv_admission_token_usage_threshold"] == 0.85


@pytest.mark.parametrize("threshold", [0, 1.5])
def test_moss_tts_local_config_rejects_invalid_kv_admission_threshold(
    threshold: float,
) -> None:
    config = MossTTSLocalPipelineConfig(model_path="dummy")
    with pytest.raises(ValueError, match="kv_admission_token_usage_threshold"):
        ConfigManager(config).merge_config(
            [
                (
                    "tts_engine.factory.kv_admission_token_usage_threshold",
                    str(threshold),
                )
            ]
        )


def test_moss_tts_local_factory_defaults_and_forwards_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.models.moss_tts_local import engine_builder, stages

    captured: list[dict[str, object]] = []

    class RecordingBuilder:
        def __init__(self, **kwargs: object) -> None:
            captured.append(kwargs)

        def build(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

    monkeypatch.setattr(
        engine_builder, "MossTtsLocalEngineBuilder", RecordingBuilder
    )

    stages.create_sglang_tts_engine_executor("dummy")
    stages.create_sglang_tts_engine_executor(
        "dummy", kv_admission_token_usage_threshold=1.0
    )

    assert captured[0]["kv_admission_token_usage_threshold"] == 0.98
    assert captured[1]["kv_admission_token_usage_threshold"] == 1.0


def test_moss_tts_local_builder_forwards_threshold_to_scheduler() -> None:
    builder = MossTtsLocalEngineBuilder(
        enable_async_decode=False,
        async_decode_min_batch_size=2,
        total_gpu_memory_fraction=None,
        codec_mem_reserve=0.0,
        kv_admission_token_usage_threshold=0.9,
    )

    assert builder.extra_scheduler_kwargs()["kv_admission_token_usage_threshold"] == 0.9
