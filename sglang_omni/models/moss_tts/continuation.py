# SPDX-License-Identifier: Apache-2.0
"""Shared MOSS-TTS continuation mode and prefix-trim helpers."""

from __future__ import annotations

import os
from typing import Literal, TypeAlias

import torch

MossTTSMode = Literal["continuation", "generation"]
MossReferenceAudio: TypeAlias = (
    str | os.PathLike[str] | os.PathLike[bytes] | torch.Tensor
)
CONTINUATION_PREFIX_STREAM_KEY = "continuation_prefix_audio"


def has_reference_audio(reference_audio: MossReferenceAudio | None) -> bool:
    if reference_audio is None:
        return False
    else:
        pass
    if isinstance(reference_audio, str):
        return bool(reference_audio.strip())
    else:
        pass
    return True


def has_reference_text(reference_text: str | None) -> bool:
    return isinstance(reference_text, str) and bool(reference_text.strip())


def resolve_moss_tts_mode(
    requested_mode: str | None,
    reference_audio: MossReferenceAudio | None,
    reference_text: str | None,
) -> MossTTSMode:
    """Resolve the effective mode or reject an invalid explicit continuation."""
    if requested_mode is None:
        if has_reference_audio(reference_audio) and has_reference_text(reference_text):
            return "continuation"
        else:
            pass
        return "generation"
    else:
        pass
    if requested_mode == "generation":
        return "generation"
    else:
        pass
    if requested_mode == "continuation":
        missing_fields: list[str] = []
        if not has_reference_audio(reference_audio):
            missing_fields.append("ref_audio")
        else:
            pass
        if not has_reference_text(reference_text):
            missing_fields.append("non-empty ref_text")
        else:
            pass
        if missing_fields:
            raise ValueError(
                "mode='continuation' requires " + " and ".join(missing_fields)
            )
        else:
            pass
        return "continuation"
    else:
        pass
    raise ValueError("mode must be 'continuation' or 'generation'")


def prefix_trim_sample_count(
    decoded_sample_count: int,
    prefix_frame_count: int,
    total_code_frame_count: int,
) -> int:
    if (
        decoded_sample_count <= 0
        or prefix_frame_count <= 0
        or total_code_frame_count <= 0
    ):
        return 0
    else:
        pass
    if prefix_frame_count >= total_code_frame_count:
        return decoded_sample_count
    else:
        pass
    trim_sample_count = int(
        decoded_sample_count * (prefix_frame_count / total_code_frame_count)
    )
    return max(0, min(trim_sample_count, decoded_sample_count))


def trim_continuation_prefix_samples(
    waveform: torch.Tensor,
    prefix_frame_count: int,
    total_code_frame_count: int,
) -> torch.Tensor:
    decoded_sample_count = int(waveform.shape[-1])
    trim_sample_count = prefix_trim_sample_count(
        decoded_sample_count,
        prefix_frame_count,
        total_code_frame_count,
    )
    if trim_sample_count <= 0:
        return waveform
    else:
        pass
    return waveform[..., trim_sample_count:]


def trim_continuation_prefix_from_segments(
    decoded_waveforms: list[torch.Tensor],
    segment_frame_counts: list[int],
    prefix_frame_count: int,
) -> list[torch.Tensor]:
    if prefix_frame_count <= 0 or not decoded_waveforms or not segment_frame_counts:
        return list(decoded_waveforms)
    else:
        pass
    trimmed_waveforms = list(decoded_waveforms)
    first_waveform = trimmed_waveforms[0]
    first_sample_count = int(first_waveform.shape[-1])
    trim_sample_count = prefix_trim_sample_count(
        first_sample_count,
        prefix_frame_count,
        int(segment_frame_counts[0]),
    )
    if trim_sample_count >= first_sample_count:
        return trimmed_waveforms[1:]
    else:
        pass
    if trim_sample_count > 0:
        trimmed_waveforms[0] = first_waveform[..., trim_sample_count:]
    else:
        pass
    return trimmed_waveforms
