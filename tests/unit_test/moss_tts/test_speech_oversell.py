# SPDX-License-Identifier: Apache-2.0
"""预留比例：按「进入 running batch 的开始时刻」是否散落来决定能少预留多少。

怕的是两件事：

1. 所有请求在同一瞬间开始，输出同步膨胀，预算却按散落来打折 —— 池子被瞬间
   撑爆。所以并发开始必须把系数顶回 1.0。
2. 标定还没稳就超卖，估算本身偏得没边。所以累计完成不足阈值时一律不超卖。
"""

from sglang_omni.models.moss_tts import speech_oversell as oversell


def _window_with(stamps: list[float]) -> oversell.ArrivalWindow:
    window = oversell.ArrivalWindow()
    for stamp in stamps:
        window.observe(stamp)
    return window


def test_scattered_starts_read_as_no_burst():
    # 10 秒窗口内每 0.5 秒一个：23 个请求，没有哪一秒明显扎堆。
    window = _window_with([i * 0.5 for i in range(23)])
    assert window.burst_ratio(12.0) < oversell.BURST_RATIO_LIMIT


def test_simultaneous_starts_read_as_burst():
    # 1024 个请求在同一时刻开始：这是真正危险的那种，必须认出来。
    window = _window_with([5.0] * 1024)
    assert window.burst_ratio(5.5) > oversell.BURST_RATIO_LIMIT


def test_empty_window_has_no_burst():
    assert oversell.ArrivalWindow().burst_ratio(1.0) == 0.0


def test_no_oversell_before_calibration_matures():
    controller = oversell.OversellController()
    controller.observe_usage(0.40)
    assert controller.settle(
        burst_ratio=1.0,
        completed_requests=oversell.OVERSELL_AFTER_COMPLETIONS - 1,
    ) == 1.0


def test_scattered_low_usage_lowers_the_ratio():
    controller = oversell.OversellController()
    controller.settle(burst_ratio=1.0, completed_requests=1000)  # 先进入可超卖状态
    controller.observe_usage(0.60)
    assert controller.settle(burst_ratio=1.0, completed_requests=1000) < 1.0


def test_ratio_never_goes_below_floor():
    controller = oversell.OversellController()
    for _ in range(50):
        controller.observe_usage(0.30)
        controller.settle(burst_ratio=1.0, completed_requests=1000)
    assert controller.reserve_ratio == oversell.RESERVE_RATIO_FLOOR


def test_simultaneous_starts_restore_full_reservation():
    controller = oversell.OversellController()
    for _ in range(5):
        controller.observe_usage(0.30)
        controller.settle(burst_ratio=1.0, completed_requests=1000)
    assert controller.reserve_ratio < 1.0

    controller.observe_usage(0.60)
    assert controller.settle(
        burst_ratio=oversell.BURST_RATIO_LIMIT + 1,
        completed_requests=1000,
    ) == 1.0


def test_usage_past_the_hard_stop_backs_off():
    controller = oversell.OversellController()
    for _ in range(3):
        controller.observe_usage(0.30)
        controller.settle(burst_ratio=1.0, completed_requests=1000)
    lowered = controller.reserve_ratio

    controller.observe_usage(oversell.HARD_STOP_USAGE)
    assert controller.settle(burst_ratio=1.0, completed_requests=1000) > lowered


def test_peak_above_target_backs_off():
    controller = oversell.OversellController()
    for _ in range(3):
        controller.observe_usage(0.30)
        controller.settle(burst_ratio=1.0, completed_requests=1000)
    lowered = controller.reserve_ratio

    controller.observe_usage(0.95)
    assert controller.settle(burst_ratio=1.0, completed_requests=1000) > lowered


def test_peak_inside_the_dead_band_holds_still():
    controller = oversell.OversellController()
    controller.observe_usage(0.30)
    controller.settle(burst_ratio=1.0, completed_requests=1000)
    held = controller.reserve_ratio

    controller.observe_usage(oversell.TARGET_PEAK_USAGE - oversell.TARGET_DEAD_BAND / 2)
    assert controller.settle(burst_ratio=1.0, completed_requests=1000) == held


def test_window_only_keeps_recent_starts():
    window = _window_with([0.0, 0.5, 1.0])
    # 越过整个窗口后，旧时刻不再参与判定。
    assert window.burst_ratio(oversell.ARRIVAL_WINDOW_S + 10.0) == 0.0


def test_genre_names_why_the_ratio_did_not_move():
    """一轮下来比例没动时，日志要能说出是哪一档挡住的。"""
    controller = oversell.OversellController()
    assert controller.genre == "cold"

    controller.settle(burst_ratio=1.0, completed_requests=0)
    assert controller.genre == "cold"

    controller.settle(
        burst_ratio=oversell.BURST_RATIO_LIMIT + 1, completed_requests=1000
    )
    assert controller.genre == "burst"
    assert controller.reserve_ratio == 1.0

    controller.observe_usage(0.50)
    controller.settle(burst_ratio=1.0, completed_requests=1000)
    assert controller.genre == "low"
    assert controller.reserve_ratio < 1.0

    controller.observe_usage(oversell.TARGET_PEAK_USAGE)
    controller.settle(burst_ratio=1.0, completed_requests=1000)
    assert controller.genre == "band"
