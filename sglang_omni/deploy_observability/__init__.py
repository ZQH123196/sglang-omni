# SPDX-License-Identifier: Apache-2.0
"""Self-contained deployment observability metrics and hooks for sglang-omni."""

from sglang_omni.deploy_observability.hooks import (
    attach_to_omni_metrics,
    record_pool_usage,
    record_scheduler_sample,
)

__all__ = [
    "attach_to_omni_metrics",
    "record_pool_usage",
    "record_scheduler_sample",
]
