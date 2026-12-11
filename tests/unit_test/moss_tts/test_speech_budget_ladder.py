# SPDX-License-Identifier: Apache-2.0
"""准入余量的三档阶梯。

怕的是：余量一直停在冷启动档，池子永远只用八成；或者冷启动就收紧，
没有标定样本时估偏，KV 被超卖。三档必须按累计完成数严格切换。
"""

from sglang_omni.models.moss_tts import speech_budget as budget


def _seed(completed: int) -> None:
    """把标定器重置成「已完成 completed 个请求」的状态。

    用 350 字 / 750 帧这一组样本：它正好等于中文默认语速 350 字/分，
    标定均值不会把默认表拉偏，测算差异只来自 safety_factor。
    """
    budget.calibrator.reset()
    for _ in range(completed):
        budget.calibrator.observe("zh", chars=350, frames=750)


def test_cold_start_keeps_twenty_percent_margin():
    _seed(budget.WARMUP_COMPLETIONS - 1)
    assert budget.safety_factor() == budget.INITIAL_SAFETY_FACTOR
    assert round(budget.theoretical_peak_limit(), 2) == 0.83


def test_settles_to_ten_percent_after_warmup():
    _seed(budget.WARMUP_COMPLETIONS)
    assert budget.safety_factor() == budget.SETTLED_SAFETY_FACTOR
    assert round(budget.theoretical_peak_limit(), 2) == 0.91


def test_tightens_to_two_percent_after_mature():
    _seed(budget.MATURE_COMPLETIONS)
    assert budget.safety_factor() == budget.MATURE_SAFETY_FACTOR
    assert round(budget.theoretical_peak_limit(), 2) == 0.98


def test_estimate_shrinks_as_calibration_matures():
    text = "字" * 350
    _seed(0)
    cold = budget.estimate_output_frames(text, "zh")
    _seed(budget.MATURE_COMPLETIONS)
    warm = budget.estimate_output_frames(text, "zh")
    assert warm < cold
