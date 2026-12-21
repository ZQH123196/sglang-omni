# SPDX-License-Identifier: Apache-2.0
"""31 语言白名单契约。

2026-12-21 自研 KV 准入/语速估算已按 Item #69 移除；语言白名单与
`additional_speech_languages` 仍保留，用于 HTTP 校验与模型能力口径。
"""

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


def test_both_checkpoints_accept_every_model_language():
    for config_cls in (MossTTSPipelineConfig, MossTTSLocalPipelineConfig):
        accepted = SUPPORTED_TTS_LANGUAGES | config_cls.additional_speech_languages
        missing = [name for name in MODEL_LANGUAGES if name not in accepted]
        assert missing == []


def test_filipino_alias_is_declared_for_both_checkpoints():
    assert "Filipino" in MossTTSPipelineConfig.additional_speech_languages
    assert "Filipino" in MossTTSLocalPipelineConfig.additional_speech_languages
