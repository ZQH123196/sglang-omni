# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TypeAlias

import pytest
import torch

from sglang_omni.models.moss_tts.continuation import (
    prefix_trim_sample_count,
    trim_continuation_prefix_samples,
)
from sglang_omni.models.moss_tts.payload_types import MossTTSState
from sglang_omni.models.moss_tts.request_builders import (
    build_moss_tts_state,
    prepare_moss_tts_request,
)
from sglang_omni.models.moss_tts.vocoder import MossTTSVocoder
from sglang_omni.proto import OmniRequest, StagePayload

N_VQ = 2
AUDIO_PAD_CODE = 1024

MessageValue: TypeAlias = str | int | float | torch.Tensor | list[torch.Tensor] | None
ProcessorMessage: TypeAlias = dict[str, MessageValue]
TtsParams: TypeAlias = dict[str, str | int | float | torch.Tensor]
RequestParams: TypeAlias = dict[str, str | int | float]


def make_payload(
    *,
    inputs: dict[str, str | torch.Tensor | list[dict[str, str | torch.Tensor]]],
    params: RequestParams | None = None,
    tts_params: TtsParams | None = None,
) -> StagePayload:
    return StagePayload(
        request_id="moss-continuation",
        request=OmniRequest(
            inputs=inputs,
            params=params or {},
            metadata={"tts_params": tts_params or {}},
        ),
        data={},
    )


class FakeReferenceEncoder:
    def __init__(self, codes: torch.Tensor) -> None:
        self.codes = codes
        self.paths: list[str] = []

    def encode(self, path: str) -> torch.Tensor:
        self.paths.append(path)
        return self.codes


class FakeContinuationProcessor:
    model_config = SimpleNamespace(
        n_vq=N_VQ,
        audio_pad_code=AUDIO_PAD_CODE,
        sampling_rate=24000,
    )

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


def continuation_payload(*, tts_params: TtsParams | None = None) -> StagePayload:
    return make_payload(
        inputs={
            "text": "hello",
            "references": [{"audio_path": "voice.wav", "text": "prefix:"}],
        },
        tts_params={"token_count": 42, "language": "en", **(tts_params or {})},
    )


def test_moss_tts_state_preserves_reference_and_token_fields() -> None:
    state = build_moss_tts_state(continuation_payload())
    assert state.ref_audio == "voice.wav"
    assert state.ref_text == "prefix:"
    assert state.token_count == 42
    assert state.language == "en"


def test_moss_delay_continuation_prompt_contract() -> None:
    processor = FakeContinuationProcessor()
    reference_codes = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.long)
    encoder = FakeReferenceEncoder(reference_codes)

    prepared = prepare_moss_tts_request(
        continuation_payload(),
        processor=processor,
        reference_encoder=encoder,
    )

    assert len(processor.calls) == 1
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
    assert prepared.state.prefix_audio_frames == 3


@pytest.mark.parametrize(
    ("tts_params", "expected_mode", "expected_messages"),
    [
        ({}, "continuation", 2),
        ({"mode": "continuation"}, "continuation", 2),
        ({"mode": "generation"}, "generation", 1),
    ],
)
def test_moss_delay_effective_mode_controls_processor_mode(
    tts_params: TtsParams,
    expected_mode: str,
    expected_messages: int,
) -> None:
    processor = FakeContinuationProcessor()
    reference_codes = torch.tensor([[7, 8]], dtype=torch.long)

    prepared = prepare_moss_tts_request(
        continuation_payload(tts_params=tts_params),
        processor=processor,
        reference_encoder=FakeReferenceEncoder(reference_codes),
    )

    conversations, mode = processor.calls[0]
    assert mode == expected_mode
    assert len(conversations[0]) == expected_messages
    if expected_mode == "continuation":
        assert len(processor.assistant_calls) == 1
        assert prepared.state.prefix_audio_frames == 1
    else:
        assert processor.assistant_calls == []
        assert prepared.state.prefix_audio_frames == 0


def test_moss_delay_falls_back_to_generation_without_reference_text() -> None:
    processor = FakeContinuationProcessor()
    payload = make_payload(
        inputs={
            "text": "hello",
            "references": [{"audio_path": "voice.wav"}],
        }
    )

    prepared = prepare_moss_tts_request(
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


def test_moss_delay_continuation_requires_encoded_tensor_prefix() -> None:
    processor = FakeContinuationProcessor()
    payload = continuation_payload()

    with pytest.raises(
        ValueError, match="requires encoded reference audio tensor codes"
    ):
        prepare_moss_tts_request(
            payload,
            processor=processor,
            reference_encoder=None,
        )


def test_moss_delay_continuation_accepts_tensor_reference_without_encoder() -> None:
    processor = FakeContinuationProcessor()
    reference_codes = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
    payload = make_payload(
        inputs={"text": "hello"},
        tts_params={"ref_audio": reference_codes, "ref_text": "prefix:"},
    )

    prepared = prepare_moss_tts_request(
        payload,
        processor=processor,
        reference_encoder=None,
    )

    assert prepared.state.prefix_audio_frames == 2
    conversations, mode = processor.calls[0]
    assert mode == "continuation"
    assert conversations[0][1]["audio_codes_list"] == [reference_codes]


def test_moss_delay_rejects_invalid_explicit_continuation() -> None:
    processor = FakeContinuationProcessor()
    payload = make_payload(
        inputs={"text": "hello"},
        tts_params={"mode": "continuation"},
    )

    with pytest.raises(ValueError, match="mode='continuation' requires"):
        prepare_moss_tts_request(
            payload,
            processor=processor,
            reference_encoder=FakeReferenceEncoder(
                torch.tensor([[1, 2]], dtype=torch.long)
            ),
        )


@pytest.mark.parametrize(
    ("decoded_samples", "prefix_frames", "total_frames", "expected"),
    [
        (40, 0, 5, 0),
        (40, 2, 5, 16),
        (40, 5, 5, 40),
        (41, 1, 3, 13),
        (0, 2, 5, 0),
    ],
)
def test_prefix_trim_sample_count_matches_upstream_ratio_formula(
    decoded_samples: int,
    prefix_frames: int,
    total_frames: int,
    expected: int,
) -> None:
    assert (
        prefix_trim_sample_count(decoded_samples, prefix_frames, total_frames)
        == expected
    )


def test_trim_continuation_prefix_samples_keeps_generated_tail() -> None:
    waveform = torch.arange(40, dtype=torch.float32)
    trimmed = trim_continuation_prefix_samples(waveform, 2, 5)
    torch.testing.assert_close(trimmed, torch.arange(16, 40, dtype=torch.float32))


def delay_rows(raw_codes: torch.Tensor) -> torch.Tensor:
    delayed = torch.full(
        (raw_codes.shape[0] + N_VQ - 1, N_VQ),
        AUDIO_PAD_CODE,
        dtype=torch.long,
    )
    for codebook in range(N_VQ):
        delayed[codebook : codebook + raw_codes.shape[0], codebook] = raw_codes[
            :, codebook
        ]
    return delayed


class FakeAudioVocoder:
    sample_rate = 24000

    def __init__(self) -> None:
        self.decoded_segments: list[list[torch.Tensor]] = []

    def decode_codes(self, segments: list[torch.Tensor]) -> list[torch.Tensor]:
        self.decoded_segments.append([segment.clone() for segment in segments])
        return [
            torch.arange(
                int(segment.shape[0]) * 8,
                dtype=torch.float32,
            )
            for segment in segments
        ]


def make_vocoder() -> tuple[MossTTSVocoder, FakeAudioVocoder]:
    audio_vocoder = FakeAudioVocoder()
    processor = SimpleNamespace(
        model_config=SimpleNamespace(
            audio_pad_code=AUDIO_PAD_CODE,
            sampling_rate=24000,
        )
    )
    vocoder = MossTTSVocoder(processor, audio_vocoder, "cpu")
    return vocoder, audio_vocoder


def test_moss_delay_vocoder_decodes_prefix_then_trims_samples() -> None:
    vocoder, audio_vocoder = make_vocoder()
    raw_codes = torch.tensor(
        [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]],
        dtype=torch.long,
    )
    state = MossTTSState(prefix_audio_frames=2)

    waveform, sample_rate = vocoder.decode_audio(state, delay_rows(raw_codes))

    decoded_segments = audio_vocoder.decoded_segments[0]
    assert len(decoded_segments) == 1
    assert torch.equal(decoded_segments[0], raw_codes)
    assert sample_rate == 24000
    torch.testing.assert_close(
        waveform,
        torch.arange(16, 40, dtype=torch.float32),
    )


def test_moss_delay_vocoder_batched_decode_trims_each_request_prefix() -> None:
    vocoder, audio_vocoder = make_vocoder()
    vocoder.nonstream_decoder = object()

    def fake_decode_segment_batches(
        segments: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        audio_vocoder.decoded_segments.append([segment.clone() for segment in segments])
        return [
            torch.arange(int(segment.shape[0]) * 8, dtype=torch.float32)
            for segment in segments
        ]

    vocoder.decode_segment_batches = fake_decode_segment_batches  # type: ignore[method-assign]
    raw_a = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.long)
    raw_b = torch.tensor([[9, 10], [11, 12], [13, 14]], dtype=torch.long)
    state_a = MossTTSState(prefix_audio_frames=1)
    state_b = MossTTSState(prefix_audio_frames=2)

    results = asyncio.run(
        vocoder.decode_batch(
            [
                (state_a, delay_rows(raw_a)),
                (state_b, delay_rows(raw_b)),
            ]
        )
    )

    assert len(audio_vocoder.decoded_segments[0]) == 2
    assert torch.equal(audio_vocoder.decoded_segments[0][0], raw_a)
    assert torch.equal(audio_vocoder.decoded_segments[0][1], raw_b)
    torch.testing.assert_close(
        results[0][0],
        torch.arange(8, 32, dtype=torch.float32),
    )
    torch.testing.assert_close(
        results[1][0],
        torch.arange(16, 24, dtype=torch.float32),
    )
