# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Literal

import pytest
from pydantic import ValidationError

from sglang_omni.models.moss_tts.continuation import resolve_moss_tts_mode
from sglang_omni.serve.protocol import (
    CreateSpeechBatchRequest,
    CreateSpeechRequest,
    SpeechBatchItem,
)
from sglang_omni.serve.speech_errors import SpeechAPIError
from sglang_omni.serve.speech_service import SpeechRequestValidator

REFERENCE_DATA_URL = "data:audio/wav;base64,UklGRg=="


@pytest.mark.parametrize(
    ("requested_mode", "reference_audio", "reference_text", "expected"),
    [
        (None, "voice.wav", "reference transcript", "continuation"),
        (None, None, "reference transcript", "generation"),
        (None, "voice.wav", None, "generation"),
        (None, "voice.wav", "", "generation"),
        (None, "voice.wav", "   ", "generation"),
        ("generation", "voice.wav", "reference transcript", "generation"),
        ("generation", None, None, "generation"),
        ("continuation", "voice.wav", "reference transcript", "continuation"),
    ],
)
def test_resolve_moss_tts_mode_matrix(
    requested_mode: str | None,
    reference_audio: str | None,
    reference_text: str | None,
    expected: Literal["continuation", "generation"],
) -> None:
    assert (
        resolve_moss_tts_mode(requested_mode, reference_audio, reference_text)
        == expected
    )


@pytest.mark.parametrize(
    ("reference_audio", "reference_text"),
    [
        (None, "reference transcript"),
        ("voice.wav", None),
        ("voice.wav", ""),
        ("voice.wav", "   "),
    ],
)
def test_resolve_moss_tts_mode_rejects_invalid_continuation(
    reference_audio: str | None,
    reference_text: str | None,
) -> None:
    with pytest.raises(ValueError, match="mode='continuation' requires"):
        resolve_moss_tts_mode(
            "continuation",
            reference_audio,
            reference_text,
        )


def test_speech_request_protocol_accepts_mode_on_single_and_batch_items() -> None:
    single = CreateSpeechRequest.model_validate(
        {"input": "hello", "mode": "continuation"}
    )
    assert single.mode == "continuation"

    batch = CreateSpeechBatchRequest.model_validate(
        {"mode": "generation", "items": [{"input": "hello"}]}
    )
    assert batch.mode == "generation"
    assert (
        SpeechBatchItem.model_validate({"input": "hello", "mode": "continuation"}).mode
        == "continuation"
    )

    with pytest.raises(ValidationError):
        CreateSpeechRequest.model_validate({"input": "hello", "mode": "invalid"})
    with pytest.raises(ValidationError):
        SpeechBatchItem.model_validate({"input": "hello", "mode": "invalid"})


@pytest.mark.parametrize(
    "payload",
    [
        {"input": "hello", "mode": "continuation", "ref_text": "reference"},
        {
            "input": "hello",
            "mode": "continuation",
            "ref_audio": REFERENCE_DATA_URL,
        },
        {
            "input": "hello",
            "mode": "continuation",
            "ref_audio": REFERENCE_DATA_URL,
            "ref_text": "   ",
        },
        {
            "input": "hello",
            "mode": "continuation",
            "references": [{"data": "UklGRg==", "media_type": "audio/wav"}],
        },
        {
            "input": "hello",
            "mode": "continuation",
            "ref_audio": REFERENCE_DATA_URL,
            "references": [{"text": "reference transcript"}],
        },
        {
            "input": "hello",
            "mode": "continuation",
            "ref_text": "reference transcript",
            "references": [{"data": "UklGRg==", "media_type": "audio/wav"}],
        },
    ],
)
def test_speech_request_rejects_invalid_continuation_with_400(
    payload: dict[str, object],
) -> None:
    service = SpeechRequestValidator(default_model="moss-tts")

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_generation_request(payload)

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "mode"


def test_speech_request_accepts_valid_continuation_and_passes_mode() -> None:
    service = SpeechRequestValidator(default_model="moss-tts")
    prepared = service.parse_generation_request(
        {
            "input": "hello",
            "mode": "continuation",
            "ref_audio": REFERENCE_DATA_URL,
            "ref_text": "reference transcript",
        }
    )
    generated = service.build_generate_request(prepared.request)
    assert generated.metadata["tts_params"]["mode"] == "continuation"
    assert prepared.request.ref_text == "reference transcript"


def test_speech_request_omits_default_mode_and_passes_override() -> None:
    service = SpeechRequestValidator(default_model="moss-tts")
    default_request = service.parse_request(
        {
            "input": "hello",
            "ref_audio": REFERENCE_DATA_URL,
            "ref_text": "reference transcript",
        }
    )
    assert (
        "mode"
        not in service.build_generate_request(default_request).metadata["tts_params"]
    )

    override_request = service.parse_request(
        {
            "input": "hello",
            "mode": "generation",
            "ref_audio": REFERENCE_DATA_URL,
            "ref_text": "reference transcript",
        }
    )
    assert (
        service.build_generate_request(override_request).metadata["tts_params"]["mode"]
        == "generation"
    )


@pytest.mark.parametrize(
    "payload",
    [
        {
            "mode": "continuation",
            "ref_audio": REFERENCE_DATA_URL,
            "items": [{"input": "hello"}],
        },
        {
            "mode": "continuation",
            "items": [{"input": "hello", "ref_text": "reference transcript"}],
        },
        {
            "mode": "continuation",
            "references": [{"data": "UklGRg==", "media_type": "audio/wav"}],
            "items": [{"input": "hello"}],
        },
        {
            "items": [
                {
                    "input": "hello",
                    "mode": "continuation",
                    "references": [{"text": "reference transcript"}],
                }
            ]
        },
        {
            "items": [
                {
                    "input": "hello",
                    "mode": "continuation",
                    "ref_audio": REFERENCE_DATA_URL,
                    "ref_text": "   ",
                }
            ]
        },
        {
            "mode": "continuation",
            "ref_audio": REFERENCE_DATA_URL,
            "items": [
                {
                    "input": "hello",
                    "references": [{"text": "reference transcript"}],
                }
            ],
        },
        {
            "mode": "continuation",
            "ref_text": "reference transcript",
            "items": [
                {
                    "input": "hello",
                    "references": [{"data": "UklGRg==", "media_type": "audio/wav"}],
                }
            ],
        },
    ],
)
def test_speech_batch_rejects_invalid_explicit_continuation_with_400(
    payload: dict[str, object],
) -> None:
    service = SpeechRequestValidator(default_model="moss-tts")

    with pytest.raises(SpeechAPIError) as exc_info:
        service.parse_batch_request(payload)

    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "mode"


@pytest.mark.parametrize(
    "payload",
    [
        {
            "mode": "continuation",
            "ref_audio": REFERENCE_DATA_URL,
            "ref_text": "reference transcript",
            "items": [{"input": "hello"}, {"input": "world"}],
        },
        {
            "mode": "continuation",
            "references": [
                {
                    "data": "UklGRg==",
                    "media_type": "audio/wav",
                    "text": "reference transcript",
                }
            ],
            "items": [{"input": "hello"}],
        },
        {
            "mode": "continuation",
            "items": [{"input": "hello", "mode": "generation"}],
        },
        {
            "mode": "continuation",
            "ref_text": "reference transcript",
            "items": [{"input": "hello", "ref_audio": REFERENCE_DATA_URL}],
        },
        {
            "items": [
                {
                    "input": "hello",
                    "mode": "continuation",
                    "ref_audio": REFERENCE_DATA_URL,
                    "ref_text": "reference transcript",
                }
            ]
        },
    ],
)
def test_speech_batch_accepts_valid_continuation_or_item_generation_override(
    payload: dict[str, object],
) -> None:
    service = SpeechRequestValidator(default_model="moss-tts")

    batch = service.parse_batch_request(payload)

    payload_items = payload["items"]
    assert isinstance(payload_items, list)
    assert len(batch.items) == len(payload_items)
    expected_inputs = [
        item["input"] for item in payload_items if isinstance(item, dict)
    ]
    assert len(expected_inputs) == len(payload_items)
    assert [item.input for item in batch.items] == expected_inputs
