# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace
from typing import TypeAlias

import pytest
import torch

from sglang_omni.models.moss_tts_local.request_builders import (
    build_moss_tts_local_state,
    prepare_moss_tts_local_request,
)
from sglang_omni.proto import OmniRequest, StagePayload

N_VQ = 2

MessageValue: TypeAlias = str | int | float | torch.Tensor | list[torch.Tensor] | None
ProcessorMessage: TypeAlias = dict[str, MessageValue]
TtsParams: TypeAlias = dict[str, str | int | float | torch.Tensor]


class FakeReferenceEncoder:
    def __init__(self, codes: torch.Tensor) -> None:
        self.codes = codes
        self.paths: list[str] = []

    def encode(self, path: str) -> torch.Tensor:
        self.paths.append(path)
        return self.codes


class FakeContinuationProcessor:
    model_config = SimpleNamespace(n_vq=N_VQ, sampling_rate=48000)

    def __init__(self) -> None:
        self.user_kwargs: list[ProcessorMessage] = []
        self.assistant_calls: list[ProcessorMessage] = []
        self.calls: list[tuple[list[list[ProcessorMessage]], str]] = []

    def build_user_message(self, **kwargs):
        self.user_kwargs.append(kwargs)
        return {"role": "user", **kwargs}

    def build_assistant_message(self, **kwargs):
        self.assistant_calls.append(kwargs)
        return {
            "role": "assistant",
            "content": kwargs.get("content", "<|audio|>"),
            "audio_codes_list": kwargs["audio_codes_list"],
        }

    def __call__(self, conversations, *, mode):
        self.calls.append((conversations, mode))
        return {"input_ids": torch.zeros((1, 4, N_VQ + 1), dtype=torch.long)}


def make_payload(
    *,
    inputs: dict[str, str | torch.Tensor | list[dict[str, str | torch.Tensor]]],
    tts_params: TtsParams | None = None,
) -> StagePayload:
    return StagePayload(
        request_id="moss-local-continuation",
        request=OmniRequest(
            inputs=inputs,
            params={},
            metadata={"tts_params": tts_params or {}},
        ),
        data={},
    )


def continuation_payload(*, tts_params: TtsParams | None = None) -> StagePayload:
    return make_payload(
        inputs={
            "text": "hello",
            "references": [{"audio_path": "voice.wav", "text": "prefix:"}],
        },
        tts_params={"token_count": 42, "language": "en", **(tts_params or {})},
    )


def test_moss_local_state_preserves_reference_and_token_fields() -> None:
    state = build_moss_tts_local_state(continuation_payload())
    assert state.ref_audio == "voice.wav"
    assert state.ref_text == "prefix:"
    assert state.token_count == 42
    assert state.language == "en"


def test_moss_local_continuation_prompt_and_prefix_codes() -> None:
    processor = FakeContinuationProcessor()
    reference_codes = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.long)
    encoder = FakeReferenceEncoder(reference_codes)

    prepared = prepare_moss_tts_local_request(
        continuation_payload(),
        processor=processor,
        reference_encoder=encoder,
    )

    conversations, mode = processor.calls[0]
    assert mode == "continuation"
    assert len(conversations) == 1
    assert len(conversations[0]) == 2
    user_message, assistant_message = conversations[0]
    assert user_message["text"] == "prefix:hello"
    assert user_message["reference"] is None
    assert user_message["tokens"] == 42
    assert assistant_message["audio_codes_list"] == [reference_codes]
    assert "<|audio_end|>" not in assistant_message["content"]
    assert encoder.paths == ["voice.wav"]
    assert torch.equal(prepared.state.prefix_audio_codes, reference_codes)
    assert prepared.state.prefix_audio_frames == 3


def test_moss_local_explicit_generation_bypasses_continuation_prompt() -> None:
    processor = FakeContinuationProcessor()
    reference_codes = torch.tensor([[7, 8], [9, 10]], dtype=torch.long)

    prepared = prepare_moss_tts_local_request(
        continuation_payload(tts_params={"mode": "generation"}),
        processor=processor,
        reference_encoder=FakeReferenceEncoder(reference_codes),
    )

    conversations, mode = processor.calls[0]
    assert mode == "generation"
    assert len(conversations[0]) == 1
    assert processor.assistant_calls == []
    assert conversations[0][0]["reference"] == [reference_codes]
    assert conversations[0][0]["text"] == "hello"
    assert prepared.state.prefix_audio_codes is None
    assert prepared.state.prefix_audio_frames == 0


def test_moss_local_falls_back_to_generation_without_reference_text() -> None:
    processor = FakeContinuationProcessor()
    payload = make_payload(
        inputs={
            "text": "hello",
            "references": [{"audio_path": "voice.wav"}],
        }
    )

    prepared = prepare_moss_tts_local_request(
        payload,
        processor=processor,
        reference_encoder=FakeReferenceEncoder(
            torch.tensor([[1, 2]], dtype=torch.long)
        ),
    )

    conversations, mode = processor.calls[0]
    assert mode == "generation"
    assert len(conversations[0]) == 1
    assert prepared.state.prefix_audio_frames == 0


def test_moss_local_continuation_requires_encoded_tensor_prefix() -> None:
    processor = FakeContinuationProcessor()
    payload = continuation_payload()

    with pytest.raises(
        ValueError, match="requires encoded reference audio tensor codes"
    ):
        prepare_moss_tts_local_request(
            payload,
            processor=processor,
            reference_encoder=None,
        )


def test_moss_local_continuation_accepts_tensor_reference_without_encoder() -> None:
    processor = FakeContinuationProcessor()
    reference_codes = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
    payload = make_payload(
        inputs={"text": "hello"},
        tts_params={"ref_audio": reference_codes, "ref_text": "prefix:"},
    )

    prepared = prepare_moss_tts_local_request(
        payload,
        processor=processor,
        reference_encoder=None,
    )

    assert torch.equal(prepared.state.prefix_audio_codes, reference_codes)
    assert prepared.state.prefix_audio_frames == 2
    conversations, mode = processor.calls[0]
    assert mode == "continuation"
    assert conversations[0][1]["audio_codes_list"] == [reference_codes]


def test_moss_local_rejects_invalid_explicit_continuation() -> None:
    processor = FakeContinuationProcessor()
    payload = make_payload(
        inputs={"text": "hello"},
        tts_params={"mode": "continuation"},
    )

    with pytest.raises(ValueError, match="mode='continuation' requires"):
        prepare_moss_tts_local_request(
            payload,
            processor=processor,
            reference_encoder=FakeReferenceEncoder(
                torch.tensor([[1, 2]], dtype=torch.long)
            ),
        )
