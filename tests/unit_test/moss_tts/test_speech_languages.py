# SPDX-License-Identifier: Apache-2.0
"""语言集合与语速表的契约。

怕的是：白名单只列一部分语言，模型支持的语言被准入层误拒；
或者新增语言只加了白名单、没加语速，估算时 KeyError。
"""

from sglang_omni.models.moss_tts import speech_budget as budget
from sglang_omni.models.moss_tts.config import MossTTSPipelineConfig
from sglang_omni.models.moss_tts_local.config import MossTTSLocalPipelineConfig
from sglang_omni.serve.protocol import SUPPORTED_TTS_LANGUAGES

# 模型卡声明的 31 种语言（engine name）。Filipino 是 Tagalog 的别名，
# 调用方仍可能传它，故一起断言可接受。
MODEL_LANGUAGES = (
    "Chinese",
    "Cantonese",
    "English",
    "Arabic",
    "Czech",
    "Danish",
    "Dutch",
    "Finnish",
    "French",
    "German",
    "Greek",
    "Hebrew",
    "Hindi",
    "Hungarian",
    "Italian",
    "Japanese",
    "Korean",
    "Macedonian",
    "Malay",
    "Persian (Farsi)",
    "Polish",
    "Portuguese",
    "Romanian",
    "Russian",
    "Spanish",
    "Swahili",
    "Swedish",
    "Tagalog",
    "Filipino",
    "Thai",
    "Turkish",
    "Vietnamese",
)


def test_every_supported_language_has_a_speech_rate():
    assert set(budget.SUPPORTED_LANGUAGES) == set(budget.SPEECH_RATE_PER_MIN)


def test_both_checkpoints_accept_every_model_language():
    for config_cls in (MossTTSPipelineConfig, MossTTSLocalPipelineConfig):
        accepted = SUPPORTED_TTS_LANGUAGES | config_cls.additional_speech_languages
        missing = [name for name in MODEL_LANGUAGES if name not in accepted]
        assert missing == []


def test_cantonese_and_tagalog_aliases_resolve():
    assert budget.resolve_language("Cantonese") == "yue"
    assert budget.resolve_language("Tagalog") == "fil"
    assert budget.resolve_language("Filipino") == "fil"
