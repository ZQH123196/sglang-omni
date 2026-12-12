# SPDX-License-Identifier: Apache-2.0
"""Speech-length budget estimation for MOSS-TTS admission control.

Given the input text, estimate how many output frames (and therefore how much
KV cache) a request is likely to consume, based on per-language speaking
rates. The MOSS-TTS pipeline uses this estimate to admit a request only when
the KV pool can hold its estimated peak footprint, so the pool never
overflows and the upstream retract path is never triggered: short texts slip
in immediately, long texts wait in the queue until space frees up.

This module is self-contained on purpose (pure stdlib): it is imported by the
MOSS-TTS request builders and the AR scheduler backend, keeping the diff
surface against upstream tiny.
"""

from __future__ import annotations

import json
import os
import threading
from collections import deque

__all__ = (
    "SUPPORTED_LANGUAGES",
    "SPEECH_RATE_PER_MIN",
    "UnsupportedLanguageError",
    "resolve_language",
    "detect_language",
    "estimate_output_frames",
    "SpeechRateCalibrator",
    "calibrator",
    "safety_factor",
    "theoretical_peak_limit",
)

# 这份语言列表是本项目自己加的，不是上游代码。
# 唯一用途：给准入估算查语速；仅仅是为了把语言的语速用于计算。
# 语言必须同时出现在 SPEECH_RATE_PER_MIN 里。
# 它不是模型能力白名单，不是产品可选语言表，也不得用来限制可选语言。
# 语言集合 = 模型支持的全部语言。新增语言时，两处必须同批加：
#   1. SUPPORTED_LANGUAGES
#   2. SPEECH_RATE_PER_MIN
# 2026-12-12：此前只列 9 种，把“查语速的前置条件”误当成了“模型能力边界”，
# 导致模型支持的语言被直接拒绝。现已按模型全量补齐。
SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "zh",
    "yue",
    "en",
    "ar",
    "cs",
    "da",
    "nl",
    "fi",
    "fr",
    "de",
    "el",
    "he",
    "hi",
    "hu",
    "it",
    "ja",
    "ko",
    "mk",
    "ms",
    "fa",
    "pl",
    "pt",
    "ro",
    "ru",
    "es",
    "sw",
    "sv",
    "fil",
    "th",
    "tr",
    "vi",
)

# 各语言朗读语速（源文本字符/分钟）。只服务准入估算，不是模型能力表。
# 字符口径 = len(text.strip())：拉丁语系含空格与标点，CJK 按字计。
# 值偏小 = 估得慢 = 多预留 KV（安全）；值偏大 = 少预留（可能超卖）。
# 取值说明：
#   - zh 350：本模型 TTS 实测后调过（300 偏严，峰值卡 0.63）。
#   - 旧值（en / ja / ko / ar / hi / es / fr / vi）：保留原值。en/ja/ko 与公开语速接近；
#     ar/hi/es/fr/vi 偏保守，先不动，避免改变已上线语言的准入。
#   - 新增 22 种：公开语速调研初值；运行期 SpeechRateCalibrator 会用真实生成帧数修正。
# 没有实测时宁可取小值：准入多留一点，比 KV 超卖安全。
SPEECH_RATE_PER_MIN: dict[str, float] = {
    "zh": 350.0,
    "yue": 250.0,
    "en": 800.0,
    "ar": 220.0,
    "cs": 820.0,
    "da": 880.0,
    "nl": 880.0,
    "fi": 900.0,
    "fr": 250.0,
    "de": 950.0,
    "el": 900.0,
    "he": 750.0,
    "hi": 200.0,
    "hu": 950.0,
    "it": 950.0,
    "ja": 300.0,
    "ko": 280.0,
    "mk": 820.0,
    "ms": 880.0,
    "fa": 800.0,
    "pl": 850.0,
    "pt": 920.0,
    "ro": 930.0,
    "ru": 850.0,
    "es": 250.0,
    "sw": 900.0,
    "sv": 870.0,
    "fil": 880.0,
    "th": 800.0,
    "tr": 900.0,
    "vi": 200.0,
}

# MOSS-TTS codec 帧率:1 小时音频 ≈ 4.5 万帧。
CODEC_FRAMES_PER_SEC = 12.5
SECONDS_PER_MIN = 60.0
# 估算余量分三档收紧:
#   冷启动   → 1.2   真实占用上限 83%
#   10 个后  → 1.1   真实占用上限 91%
#   20 个后  → 1.02  真实占用上限 98%
# 累计样本越多,标定语速越贴近实测,余量可以收得越紧。
INITIAL_SAFETY_FACTOR = 1.2
SETTLED_SAFETY_FACTOR = 1.1
MATURE_SAFETY_FACTOR = 1.0 / 0.98
WARMUP_COMPLETIONS = 10
MATURE_COMPLETIONS = 20

# 标定值持久化路径(用户级缓存目录,不放仓库内)。重启后从该文件加载上次
# 标定样本,避免从零重新攒 5 个样本才能覆盖默认表。多进程(DP)各持单例
# 各自读写,竞态最坏情况是文件损坏→下次加载失败→从空开始(best-effort,不报错)。
_CALIBRATION_CACHE_PATH = os.path.join(
    os.path.expanduser("~"), ".cache", "sglang-omni", "speech_rate_calibration.json"
)


class UnsupportedLanguageError(ValueError):
    """请求文本不属于支持的语言白名单(不支持语言报错反馈)。"""


# 显式语言参数的别名表：调用方传 language 时先归一化。
# 这是本项目自己加的归一化表；未收录的写法会报“不支持语言”。
# 新增语言时，这里同步补英文名、语言码与常用中文名。
_LANGUAGE_ALIASES: dict[str, str] = {
    "zh": "zh", "zh-cn": "zh", "zh-tw": "zh", "chinese": "zh", "中文": "zh",
    "汉语": "zh", "普通话": "zh",
    "yue": "yue", "yue-hant": "yue", "yue-hant-hk": "yue",
    "cantonese": "yue", "粤语": "yue", "粵語": "yue",
    "en": "en", "en-us": "en", "en-gb": "en", "english": "en", "英语": "en", "英語": "en",
    "ar": "ar", "ar-sa": "ar", "arabic": "ar", "阿拉伯语": "ar", "عربي": "ar",
    "cs": "cs", "cs-cz": "cs", "czech": "cs", "捷克语": "cs",
    "da": "da", "da-dk": "da", "danish": "da", "丹麦语": "da",
    "nl": "nl", "nl-nl": "nl", "dutch": "nl", "荷兰语": "nl",
    "fi": "fi", "fi-fi": "fi", "finnish": "fi", "芬兰语": "fi",
    "fr": "fr", "fr-fr": "fr", "french": "fr", "法语": "fr",
    "de": "de", "de-de": "de", "german": "de", "德语": "de",
    "el": "el", "el-gr": "el", "greek": "el", "希腊语": "el",
    "he": "he", "he-il": "he", "hebrew": "he", "希伯来语": "he",
    "hi": "hi", "hi-in": "hi", "hindi": "hi", "印地语": "hi", "印地文": "hi",
    "hu": "hu", "hu-hu": "hu", "hungarian": "hu", "匈牙利语": "hu",
    "it": "it", "it-it": "it", "italian": "it", "意大利语": "it",
    "ja": "ja", "jp": "ja", "japanese": "ja", "日语": "ja", "日本语": "ja",
    "ko": "ko", "kr": "ko", "korean": "ko", "韩语": "ko", "한국어": "ko",
    "mk": "mk", "mk-mk": "mk", "macedonian": "mk", "马其顿语": "mk",
    "ms": "ms", "ms-my": "ms", "malay": "ms", "马来语": "ms",
    "fa": "fa", "fa-ir": "fa", "persian": "fa", "persian (farsi)": "fa",
    "farsi": "fa", "波斯语": "fa",
    "pl": "pl", "pl-pl": "pl", "polish": "pl", "波兰语": "pl",
    "pt": "pt", "pt-br": "pt", "pt-pt": "pt", "portuguese": "pt", "葡萄牙语": "pt",
    "ro": "ro", "ro-ro": "ro", "romanian": "ro", "罗马尼亚语": "ro",
    "ru": "ru", "ru-ru": "ru", "russian": "ru", "俄语": "ru",
    "es": "es", "es-es": "es", "es-mx": "es", "es-us": "es", "spanish": "es", "西班牙语": "es",
    "sw": "sw", "sw-ke": "sw", "swahili": "sw", "斯瓦希里语": "sw",
    "sv": "sv", "sv-se": "sv", "swedish": "sv", "瑞典语": "sv",
    "fil": "fil", "fil-ph": "fil", "tl": "fil", "tagalog": "fil",
    "filipino": "fil", "菲律宾语": "fil",
    "th": "th", "th-th": "th", "thai": "th", "泰语": "th",
    "tr": "tr", "tr-tr": "tr", "turkish": "tr", "土耳其语": "tr",
    "vi": "vi", "vi-vn": "vi", "vietnamese": "vi", "越南语": "vi",
}


def resolve_language(spec: str) -> str:
    """把显式语言参数(代码/别名)归一化为白名单语言,未知则报错。

    显式语言优先于文本检测:西/法文本若全部是 ASCII(无重音),字符检测
    无法与英语区分,调用方通过 ``language`` 参数指定可避免按英语低估。
    """
    if not spec:
        raise UnsupportedLanguageError(
            "MOSS-TTS unsupported language: empty language spec"
        )
    key = spec.strip().lower()
    lang = _LANGUAGE_ALIASES.get(key)
    if lang is None:
        raise UnsupportedLanguageError(
            f"MOSS-TTS unsupported language: {spec!r}; supported: "
            f"{SUPPORTED_LANGUAGES}"
        )
    return lang


class SpeechRateCalibrator:
    """运行时语速标定器(按语言,滑动窗口)。

    每个完成的请求把 (输入字符数, 实际生成帧数) 计入该语言的**最近
    :attr:`MAX_SAMPLES` 个样本**(超出丢弃最旧);累计达到 :attr:`MIN_SAMPLES`
    个有效样本后,:meth:`effective_rate` 返回实测均值语速(字符/分钟),用于
    覆盖默认语速表——每次估算都实时查当前标定值,随负载自动适应。

    异常剔除:偏离均值超过 :attr:`OUTLIER_RATIO`(50%)的样本视为生成错误
    (如输出直接奔 max_new_tokens 上限、或 0 值),不参与均值计算;剔除后
    剩余样本不足 :attr:`MIN_SAMPLES` 则返回 None(回退默认表)。

    实测均值仍按"宁多勿少"原则:估算函数统一再乘 :func:`safety_factor`
    (冷启动 20% / 收敛后 10% 波动余量)预留。``frames <= 0`` 的失败请求不参与统计。

    持久化:构造时从 ``cache_path`` 加载上次样本(JSON,每语言一个
    [(chars, frames), ...] 列表);每次 :meth:`observe` / :meth:`reset`
    后同步写回。重启不丢标定值,新请求 preprocess 立即用上次实测语速
    而非默认表,避免"重启后前 5 个请求用默认 300 估算偏大、进 running
    后估算冻住、running_committed_future 偏大压死 effective_free"的
    时序盲区。多进程(DP)各持单例各自读写,竞态最坏情况是文件损坏→
    下次加载失败→从空开始(best-effort,不报错)。
    """

    MIN_SAMPLES = 5
    MAX_SAMPLES = 50
    OUTLIER_RATIO = 0.5

    def __init__(self, cache_path: str | None = None) -> None:
        self._lock = threading.Lock()
        self._samples: dict[str, deque[tuple[int, int]]] = {}
        self._cache_path = cache_path
        self._load_cache()

    def _load_cache(self) -> None:
        if not self._cache_path:
            return
        try:
            with open(self._cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for lang, samples in data.items():
                bucket = deque(maxlen=self.MAX_SAMPLES)
                bucket.extend(
                    (int(chars), int(frames)) for chars, frames in samples
                )
                self._samples[lang] = bucket
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            # 首次启动或缓存损坏,从空开始(best-effort)。
            pass

    def _save_cache(self) -> None:
        if not self._cache_path:
            return
        try:
            cache_dir = os.path.dirname(self._cache_path)
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
            data = {
                lang: [list(pair) for pair in bucket]
                for lang, bucket in self._samples.items()
            }
            with open(self._cache_path, "w", encoding="utf-8") as f:
                json.dump(data, f)
        except OSError:
            # 缓存写入失败不影响运行时标定,仅下次重启丢这批样本。
            pass

    def observe(self, lang: str, chars: int, frames: int) -> None:
        """记录一个已完成请求的 (字符数, 实际生成帧数),并写回缓存。"""
        if frames <= 0 or chars <= 0:
            return
        with self._lock:
            bucket = self._samples.setdefault(
                lang, deque(maxlen=self.MAX_SAMPLES)
            )
            bucket.append((int(chars), int(frames)))
            self._save_cache()

    @property
    def completed_requests(self) -> int:
        """有效完成样本数:由持久化的滑窗样本派生,重启/reset 天然一致。

        每语言滑窗上限 50,饱和后不再增长,但阈值 10 / 20 都早已满足,不影响切换。
        """
        with self._lock:
            return sum(len(bucket) for bucket in self._samples.values())

    def effective_rate(self, lang: str) -> float | None:
        """实测均值语速(字符/分钟);样本不足或剔除后不足则返回 None。"""
        with self._lock:
            bucket = self._samples.get(lang)
            if bucket is None or len(bucket) < self.MIN_SAMPLES:
                return None
            per_min = CODEC_FRAMES_PER_SEC * SECONDS_PER_MIN
            rates = [chars * per_min / frames for chars, frames in bucket]
            base = sum(rates) / len(rates)
            if base <= 0:
                return None
            kept = [
                (chars, frames)
                for (chars, frames), rate in zip(bucket, rates)
                if abs(rate - base) / base <= self.OUTLIER_RATIO
            ]
            if len(kept) < self.MIN_SAMPLES:
                return None
            total_chars = sum(chars for chars, _ in kept)
            total_minutes = sum(frames for _, frames in kept) / per_min
            if total_minutes <= 0:
                return None
            return total_chars / total_minutes

    def sample_count(self, lang: str) -> int:
        with self._lock:
            bucket = self._samples.get(lang)
            return len(bucket) if bucket else 0

    def reset(self, lang: str | None = None) -> None:
        """清空全部或指定语言的标定统计(测试/运维用),并写回缓存。"""
        with self._lock:
            if lang is None:
                self._samples.clear()
            else:
                self._samples.pop(lang, None)
            self._save_cache()


# 进程级单例:单进程 pipeline 内所有请求共享同一份标定统计。
# 加载 ~/.cache/sglang-omni/speech_rate_calibration.json,重启复用上次标定样本。
calibrator = SpeechRateCalibrator(cache_path=_CALIBRATION_CACHE_PATH)


def safety_factor() -> float:
    """估算余量:按累计完成数分三档收紧。

    冷启动没有标定样本,估算可能偏得没边,留 20% 余量防超卖;累计
    WARMUP_COMPLETIONS 个有效完成后,语速已由实测标定,余量收窄到 10%;
    累计 MATURE_COMPLETIONS 个后估算已贴近真实峰值,余量收窄到 2%,
    让池利用率逼近 98%。
    """
    completed = calibrator.completed_requests
    if completed >= MATURE_COMPLETIONS:
        return MATURE_SAFETY_FACTOR
    if completed >= WARMUP_COMPLETIONS:
        return SETTLED_SAFETY_FACTOR
    return INITIAL_SAFETY_FACTOR


def theoretical_peak_limit() -> float:
    """真实 token usage 的理论硬上限 = 1 / safety_factor()。

    准保证 Σ估算峰值 ≤ 池总量,而估算峰值 = 实际峰值 × safety_factor,
    所以真实占用峰值不可能超过 total / safety_factor:1.2 → 0.83,
    1.1 → 0.91,1.02 → 0.98。请求错峰完成只会让实测比这个上限更低。
    """
    return 1.0 / safety_factor()


def _calibrated_rate(lang: str) -> float:
    """取该语言的估算语速:标定均值(限幅)优先,否则默认表。"""
    default = SPEECH_RATE_PER_MIN[lang]
    measured = calibrator.effective_rate(lang)
    if measured is None:
        return default
    # 限幅:异常样本(超长/超短音频)拉偏时,不让标定值偏离默认表太远。
    return max(min(measured, default * 2.0), default * 0.5)


def _script_span(text: str) -> dict[str, int]:
    """统计文本中各 Unicode 脚本的字符数。

    优先级(顺序即优先级):日文假名 > 谚文 > 天城文 > 阿拉伯文 > 越南声调
    拉丁 > CJK 汉字 > 西/法重音拉丁;基础拉丁与常见标点记为中性的 ``base``,
    其余非 ASCII 字符记入 ``other``(用于识别白名单外的语言,如俄语/泰文)。
    """
    counts = {
        "ja": 0,
        "ko": 0,
        "hi": 0,
        "ar": 0,
        "vi": 0,
        "zh": 0,
        "accent": 0,
        "base": 0,
        "other": 0,
    }
    for ch in text:
        code = ord(ch)
        if 0x3040 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF:
            counts["ja"] += 1  # 平假名 / 片假名(含片假名扩展)
        elif 0x1100 <= code <= 0x11FF or 0xAC00 <= code <= 0xD7AF:
            counts["ko"] += 1  # 谚文字母 / 谚文音节
        elif 0x0900 <= code <= 0x097F:
            counts["hi"] += 1  # 天城文(印地语)
        elif 0x0600 <= code <= 0x06FF:
            counts["ar"] += 1  # 阿拉伯文
        elif 0x1EA0 <= code <= 0x1EF9:
            counts["vi"] += 1  # 越南语声调拉丁扩展
        elif 0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF:
            counts["zh"] += 1  # CJK 汉字(含扩展 A)
        elif 0x00C0 <= code <= 0x00FF:
            counts["accent"] += 1  # 西/法重音拉丁(两语言字符集相同,同档估算)
        elif 0x0020 <= code <= 0x007E or 0x00A0 <= code <= 0x00BF:
            counts["base"] += 1  # 基础拉丁 / 常见标点(中性)
        else:
            counts["other"] += 1
    return counts


def detect_language(text: str) -> str:
    """检测文本主导语言;不在白名单则抛 :class:`UnsupportedLanguageError`。

    规则:
    - 空文本视为英语档(估算为 0,不影响准入);
    - 纯 ASCII / 基础拉丁文本 → ``en``;
    - 出现重音拉丁且无其他决定性脚本 → ``es``(西班牙/法语同档,语速同为 250);
    - 其余取决定性脚本(假名/谚文/天城文/阿拉伯/越南/汉字)中字符数最多者;
    - 混合文本按出现的最重脚本估算,方向偏保守(宁多勿少);
    - 主要字符属于白名单外脚本(西里尔、泰文等)→ 抛"不支持语言"错误。
    """
    if not text or not text.strip():
        return "en"
    counts = _script_span(text)
    decisive = {
        key: counts[key]
        for key in ("ja", "ko", "hi", "ar", "vi", "zh", "accent")
    }
    total_decisive = sum(decisive.values())
    if total_decisive == 0:
        if counts["other"] > 0:
            raise UnsupportedLanguageError(
                "MOSS-TTS unsupported language: text is not in "
                f"{SUPPORTED_LANGUAGES}"
            )
        return "en"
    if decisive["accent"] > 0 and total_decisive == decisive["accent"]:
        return "es"
    return max(decisive, key=decisive.get)


def estimate_output_frames(text: str, lang: str | None = None) -> int:
    """估算文本最多生成多少输出帧(含自适应波动余量)。

    公式:字符数 / 语速(字符/分) × 60 秒 × 12.5Hz × safety_factor()。
    语速优先取运行时标定均值(≥5 个样本后生效),否则用默认表;每次调用
    实时查询,负载变化后自动跟随。安全系数随累计完成数分三档收紧:
    10 个后由 1.2 收紧到 1.1,20 个后再收紧到 1.02,估算逐步贴近真实峰值。
    """
    if lang is None:
        lang = detect_language(text)
    if lang not in SPEECH_RATE_PER_MIN:
        raise UnsupportedLanguageError(
            f"MOSS-TTS unsupported language: {lang!r}; supported: "
            f"{SUPPORTED_LANGUAGES}"
        )
    chars = len(text.strip())
    if chars == 0:
        return 0
    rate = _calibrated_rate(lang)
    minutes = chars / rate
    frames = int(
        minutes * SECONDS_PER_MIN * CODEC_FRAMES_PER_SEC * safety_factor()
    )
    return max(frames, 1)
