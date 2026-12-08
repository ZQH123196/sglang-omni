# SPDX-License-Identifier: Apache-2.0
"""准入的真实占用读数必须与准入预算同一把尺子。

怕的是这一种：一批请求收尾后，它们的 KV 不回 free list，而是挂在 radix
树上变成可驱逐。只用 ``available_size()`` 读占用，会把这部分算成"已用"，
读数瞬间冲到 0.99 → 硬上限中止放行 → 没人跑就没人触发驱逐 → 准入永久
停摆。2026-12-09 整书实测就是它：running 掉到个位数，排队 958 个全被
暂缓，同时账本读到 0.00。
"""

import types

from sglang_omni.scheduling.omni_scheduler import OmniScheduler


class _FakePool:
    """只回答 available_size() 与 size 的 KV 池替身。"""

    def __init__(self, size: int, available: int) -> None:
        self.size = size
        self._available = available

    def available_size(self) -> int:
        return self._available


class _FakeTreeCache:
    """radix 树替身：evictable_size 可以是属性也可以是方法。"""

    def __init__(self, evictable: int) -> None:
        self.evictable_size = evictable


def _usage_with(*, total: int, available: int, evictable: int) -> float:
    """按真实代码路径算占用：两个方法都从 OmniScheduler 上借。"""
    scheduler = types.SimpleNamespace(
        token_to_kv_pool_allocator=_FakePool(total, available),
        tree_cache=_FakeTreeCache(evictable),
        max_total_num_tokens=0,
    )
    scheduler._speech_pool_available = types.MethodType(
        OmniScheduler._speech_pool_available, scheduler
    )
    return OmniScheduler._speech_real_usage(scheduler)


def test_evictable_cache_does_not_count_as_usage():
    # 池子空着，但一批请求的 KV 全挂在 radix 上可驱逐：占用必须读 0。
    assert _usage_with(total=1000, available=0, evictable=1000) == 0.0


def test_running_requests_still_count_as_usage():
    # 真在跑的请求占着 KV：既不在 free list，也不可驱逐，必须算占用。
    assert _usage_with(total=1000, available=400, evictable=0) == 0.6


def test_usage_saturates_at_zero_when_cache_over_reports():
    # 可驱逐量被多算时不能出现负占用。
    assert _usage_with(total=1000, available=100, evictable=2000) == 0.0


def test_zero_pool_size_reads_zero():
    assert _usage_with(total=0, available=0, evictable=0) == 0.0
