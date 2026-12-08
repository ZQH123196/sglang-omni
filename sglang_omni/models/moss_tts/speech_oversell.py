# SPDX-License-Identifier: Apache-2.0
"""准入的预留比例：按到达时间区间决定能少预留多少未来输出。

## 为什么需要它

准入按「每个在跑请求的**全部**预计输出」扣空间。这是零超卖的算法，代价是
真实占用上不去：请求持续准入、错峰收尾，同一时刻总有一批请求还没长到
估算值，实测峰值因此远低于账本上限（观测数据：账本 0.97，真实 0.66~0.80）。

## 风险到底是什么

不是「预留得少」，是「同一时刻一起长」。若 K 个请求在同一瞬间被放行，它们
的输出会同步膨胀，任何一个都来不及腾出位置。若到达在时间上是散落的，
膨胀点也散落，池子有空隙可周转。

因此本模块的判据是**请求进入 sglang-omni 的开始时刻是否散落**，不是累计
完成数：

- 开始时刻密集（同一秒内进入量远超窗口均值）→ 系数回到 1.0，全预留。
- 开始时刻散落 → 系数允许小于 1.0，按比例预留，把真实占用推向目标峰值。

「开始时刻」指请求被放行、进入 running batch 的那一刻，不是客户端提交的
时刻。同一毫秒提交、分几秒才被放行的请求，其输出膨胀本来就是错开的。

## 反馈

预留比例本身由 AIMD 调：控制窗结束时看窗内真实占用峰值，低于目标就下调，
高于目标就回头上调。上下限与步长见下方常量；首档（累计完成不足
``OVERSELL_AFTER_COMPLETIONS`` 个）一律不超卖，标定未稳时不赌。

硬上限（``HARD_STOP_USAGE``）不在这里，由调度器每轮实时读：占用到顶就一轮不放。
"""

from __future__ import annotations

import math
from collections import Counter, deque

# 开始时刻统计的滑动窗口（秒）。与一个控制窗同长：burst 只影响一个窗。
ARRIVAL_WINDOW_S = 10.0

# 判定「同一时刻」的粒度（秒）。请求以 1 秒为桶归并。
BURST_BUCKET_S = 1.0

# 同一秒进入量 ÷ 窗口均值超过此倍数，视为同时开始，当轮不超卖。
BURST_RATIO_LIMIT = 3.0

# 真实占用目标。低于目标说明池子还有余量，可以再放。
TARGET_PEAK_USAGE = 0.90

# 低于「目标 − 该值」才下调系数；避免在目标附近来回抖。
TARGET_DEAD_BAND = 0.05

# 硬上限：真实占用到此，调度器一轮不放行。只做兜底，正常控制不该碰到。
HARD_STOP_USAGE = 0.95

# 预留比例下限：再不济也留四成未来输出，不让池子裸奔。
RESERVE_RATIO_FLOOR = 0.40

# AIMD 步长。上调比下调快：超卖的代价（OOM / 驱逐重算）远高于保守的代价。
RESERVE_RATIO_STEP_DOWN = 0.10
RESERVE_RATIO_STEP_UP = 0.20

# 累计完成多少个请求后才允许超卖。标定未稳时估算可能偏得没边。
OVERSELL_AFTER_COMPLETIONS = 100

# 控制窗长度（秒）。一个窗结束才裁决一次系数。
CONTROL_INTERVAL_S = 10.0


class ArrivalWindow:
    """记录请求进入 running batch 的时刻，给出「开始时刻有多集中」的读数。

    只记时刻，不记请求本身：判据是时间分布，与请求大小无关。
    """

    def __init__(self, window_s: float = ARRIVAL_WINDOW_S) -> None:
        self._window_s = window_s
        self._stamps: deque[float] = deque()

    def observe(self, now: float) -> None:
        self._stamps.append(now)
        self._trim(now)

    def _trim(self, now: float) -> None:
        limit = now - self._window_s
        while self._stamps and self._stamps[0] < limit:
            self._stamps.popleft()

    def burst_ratio(self, now: float) -> float:
        """最高 1 秒进入量 ÷ 全窗口平均每秒进入量。

        散落开始 ≈ 1；1024 个请求在同一瞬间开始约为窗口秒数。
        样本为空返回 0（没有请求开始，谈不上同时）。
        """
        self._trim(now)
        total = len(self._stamps)
        if total == 0:
            return 0.0
        buckets = Counter(math.floor(stamp / BURST_BUCKET_S) for stamp in self._stamps)
        peak = max(buckets.values())
        mean = total / (self._window_s / BURST_BUCKET_S)
        if mean <= 0:
            return 0.0
        return peak / mean


class OversellController:
    """AIMD 调节预留系数。只为裁决，不做 IO、不读调度器状态。"""

    def __init__(self) -> None:
        self._reserve_ratio = 1.0
        self._peak_usage = 0.0
        self._last_reason = "初始：全预留"
        # 裁决类别的稳定标识。与 reason 分开：reason 带读数会每次变，
        # 类别只在「为什么这么裁」变了才变，日志按类别变化打点才有意义。
        self._last_genre = "cold"

    @property
    def reserve_ratio(self) -> float:
        return self._reserve_ratio

    @property
    def peak_usage(self) -> float:
        return self._peak_usage

    @property
    def reason(self) -> str:
        """上一次裁决的原因，供日志用。"""
        return self._last_reason

    @property
    def genre(self) -> str:
        """上一次裁决的类别：cold / burst / hard / low / high / band。"""
        return self._last_genre

    def observe_usage(self, usage: float) -> None:
        """记一个窗内的真实占用读数；控制器自己取窗内峰值。"""
        if usage > self._peak_usage:
            self._peak_usage = usage

    def settle(self, *, burst_ratio: float, completed_requests: int) -> float:
        """一个控制窗结束时裁决一次，返回新的系数。"""
        if completed_requests < OVERSELL_AFTER_COMPLETIONS:
            self._reserve_ratio = 1.0
            self._last_genre = "cold"
            self._last_reason = (
                f"累计完成不足 {OVERSELL_AFTER_COMPLETIONS} 个"
                f"（{completed_requests}），不超卖"
            )
        elif burst_ratio > BURST_RATIO_LIMIT:
            self._reserve_ratio = 1.0
            self._last_genre = "burst"
            self._last_reason = f"到达集中（并发度 {burst_ratio:.1f}），回到全预留"
        elif self._peak_usage >= HARD_STOP_USAGE:
            self._last_genre = "hard"
            self._reserve_ratio = min(1.0, self._reserve_ratio + RESERVE_RATIO_STEP_UP)
            self._last_reason = (
                f"占用碰硬上限 {self._peak_usage:.2f}，"
                f"预留比例回调到 {self._reserve_ratio:.2f}"
            )
        elif self._peak_usage < TARGET_PEAK_USAGE - TARGET_DEAD_BAND:
            before = self._reserve_ratio
            self._last_genre = "low"
            self._reserve_ratio = max(
                RESERVE_RATIO_FLOOR, self._reserve_ratio - RESERVE_RATIO_STEP_DOWN
            )
            self._last_reason = (
                f"峰值 {self._peak_usage:.2f} 低于目标 {TARGET_PEAK_USAGE:.2f}，"
                f"预留比例 {before:.2f} → {self._reserve_ratio:.2f}"
            )
        elif self._peak_usage > TARGET_PEAK_USAGE:
            before = self._reserve_ratio
            self._last_genre = "high"
            self._reserve_ratio = min(1.0, self._reserve_ratio + RESERVE_RATIO_STEP_UP)
            self._last_reason = (
                f"峰值 {self._peak_usage:.2f} 超过目标 {TARGET_PEAK_USAGE:.2f}，"
                f"预留比例 {before:.2f} → {self._reserve_ratio:.2f}"
            )
        else:
            self._last_genre = "band"
            self._last_reason = (
                f"峰值 {self._peak_usage:.2f} 在目标带内，"
                f"预留比例保持 {self._reserve_ratio:.2f}"
            )
        self._peak_usage = 0.0
        return self._reserve_ratio
