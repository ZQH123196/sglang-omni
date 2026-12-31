# SPDX-License-Identifier: Apache-2.0
"""Lightweight NVML GPU sampler for deployment observability metrics."""

from __future__ import annotations

import importlib
import logging
import os
import threading
from typing import Protocol

from sglang_omni.deploy_observability import metrics as deploy_metrics

LOGGER = logging.getLogger(__name__)
GPU_SAMPLER_INTERVAL_SECONDS = 5.0
GPU_SAMPLER_THREAD_NAME = "sglang-deploy-gpu-sampler"
GPU_SAMPLER_LOCK = threading.Lock()
GPU_SAMPLER_STOP_EVENT = threading.Event()
GPU_SAMPLER_THREAD: threading.Thread | None = None
GPU_SAMPLER_WARNING_EMITTED = False


class NvmlUtilization(Protocol):
    gpu: int


class NvmlMemory(Protocol):
    used: int


class NvmlModule(Protocol):
    def nvmlInit(self) -> None: ...

    def nvmlShutdown(self) -> None: ...

    def nvmlDeviceGetCount(self) -> int: ...

    def nvmlDeviceGetHandleByIndex(self, index: int) -> object: ...

    def nvmlDeviceGetUtilizationRates(self, handle: object) -> NvmlUtilization: ...

    def nvmlDeviceGetMemoryInfo(self, handle: object) -> NvmlMemory: ...

    def nvmlDeviceGetPowerUsage(self, handle: object) -> float: ...


def load_pynvml() -> NvmlModule | None:
    """Import pynvml when available; return None on any import failure."""
    try:
        module = importlib.import_module("pynvml")
    except Exception:
        return None
    else:
        return module


def log_sampler_warning_once(message: str) -> None:
    """Emit one low-noise warning per process when GPU sampling is unavailable."""
    global GPU_SAMPLER_WARNING_EMITTED
    with GPU_SAMPLER_LOCK:
        if GPU_SAMPLER_WARNING_EMITTED:
            return
        else:
            pass
        GPU_SAMPLER_WARNING_EMITTED = True
    LOGGER.warning("GPU sampler disabled: %s", message)


def resolve_gpu_dp_rank(dp_rank: object | None) -> object | None:
    """Resolve the dp_rank label for GPU samples."""
    if dp_rank is not None:
        return dp_rank
    else:
        pass
    configured_rank = os.environ.get("SGLANG_OMNI_DP_RANK")
    if configured_rank:
        return configured_rank
    else:
        return None


def sample_gpu_metrics(
    nvml: NvmlModule | None = None,
    dp_rank: object | None = None,
) -> bool:
    """Sample every visible GPU once and update the GPU gauges."""
    try:
        module = nvml if nvml is not None else load_pynvml()
        if module is None:
            log_sampler_warning_once("pynvml is not available")
            return False
        else:
            pass
        device_count = int(module.nvmlDeviceGetCount())
        resolved_rank = resolve_gpu_dp_rank(dp_rank)
        for gpu_index in range(device_count):
            try:
                handle = module.nvmlDeviceGetHandleByIndex(gpu_index)
                utilization = module.nvmlDeviceGetUtilizationRates(handle)
                memory = module.nvmlDeviceGetMemoryInfo(handle)
                utilization_ratio = float(utilization.gpu) / 100.0
                memory_used_bytes = float(memory.used)
                power_watts: float | None
                try:
                    power_watts = float(module.nvmlDeviceGetPowerUsage(handle)) / 1000.0
                except Exception:
                    power_watts = None
                else:
                    pass
                deploy_metrics.set_gpu_metrics(
                    resolved_rank,
                    gpu_index,
                    utilization_ratio=utilization_ratio,
                    memory_used_bytes=memory_used_bytes,
                    power_watts=power_watts,
                )
            except Exception:
                log_sampler_warning_once(
                    f"failed to read GPU {gpu_index} metrics"
                )
            else:
                pass
        return True
    except Exception as exc:
        log_sampler_warning_once(f"{type(exc).__name__}: {exc}")
        return False


def gpu_sampler_loop(
    stop_event: threading.Event,
    interval_seconds: float,
    dp_rank: object | None = None,
) -> None:
    """Background loop that samples NVML every interval until stopped."""
    module = load_pynvml()
    if module is None:
        log_sampler_warning_once("pynvml is not available")
        return
    else:
        pass
    try:
        module.nvmlInit()
    except Exception as exc:
        log_sampler_warning_once(f"{type(exc).__name__}: {exc}")
        return
    else:
        pass
    try:
        while not stop_event.is_set():
            sample_gpu_metrics(module, dp_rank)
            if stop_event.wait(interval_seconds):
                return
            else:
                pass
    finally:
        try:
            module.nvmlShutdown()
        except Exception:
            pass
        else:
            pass


def start_gpu_sampler(
    interval_seconds: float | None = None,
    dp_rank: object | None = None,
) -> bool:
    """Start the daemon GPU sampler once; never raise to callers."""
    global GPU_SAMPLER_THREAD
    try:
        interval = (
            GPU_SAMPLER_INTERVAL_SECONDS
            if interval_seconds is None
            else float(interval_seconds)
        )
        if interval <= 0.0:
            interval = GPU_SAMPLER_INTERVAL_SECONDS
        else:
            pass
        with GPU_SAMPLER_LOCK:
            if GPU_SAMPLER_THREAD is not None and GPU_SAMPLER_THREAD.is_alive():
                return False
            else:
                pass
            GPU_SAMPLER_STOP_EVENT.clear()
            thread = threading.Thread(
                target=gpu_sampler_loop,
                args=(GPU_SAMPLER_STOP_EVENT, interval, dp_rank),
                name=GPU_SAMPLER_THREAD_NAME,
                daemon=True,
            )
            GPU_SAMPLER_THREAD = thread
            thread.start()
            return True
    except Exception:
        LOGGER.debug("GPU sampler start failed", exc_info=True)
        return False


def stop_gpu_sampler(timeout_seconds: float = 1.0) -> None:
    """Stop the daemon GPU sampler if running; never raise to callers."""
    global GPU_SAMPLER_THREAD
    try:
        with GPU_SAMPLER_LOCK:
            thread = GPU_SAMPLER_THREAD
            GPU_SAMPLER_STOP_EVENT.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout_seconds)
        else:
            pass
        with GPU_SAMPLER_LOCK:
            if (
                thread is not None
                and GPU_SAMPLER_THREAD is thread
                and not thread.is_alive()
            ):
                GPU_SAMPLER_THREAD = None
            else:
                pass
    except Exception:
        LOGGER.debug("GPU sampler stop failed", exc_info=True)
