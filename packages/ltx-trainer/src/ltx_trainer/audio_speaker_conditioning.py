# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Sequence

import torch


_CHARACTER_RE = re.compile(r"^character(\d+)$", re.IGNORECASE)


@dataclass(frozen=True)
class AudioSpeakerConditioningConfig:
    max_speakers: int = 8
    token_duration_s: float = 0.04


def speaker_label_to_id(label: str | None, max_speakers: int = 8) -> int:
    """Map character labels to ids. 0 is reserved for none/no-speech/room tone."""
    if not label:
        return 0
    match = _CHARACTER_RE.match(label.strip())
    if not match:
        return 0
    speaker_id = int(match.group(1))
    if speaker_id < 1 or speaker_id > max_speakers:
        return 0
    return speaker_id


def is_no_speech_text(text: str | None) -> bool:
    if not text:
        return False
    normalized = text.strip().lower()
    return normalized in {"none", "<no speech>", "no speech", "nospeech", "<nospeech>"}


def build_active_speaker_ids_from_segments(
    audio_segments: Sequence[dict[str, Any]],
    audio_seq_len: int,
    device: torch.device | str,
    max_speakers: int = 8,
    token_duration_s: float = 0.04,
) -> torch.Tensor:
    """Create per-audio-token active speaker ids from structured audio segments.

    The returned tensor has shape ``(audio_seq_len,)``. Id 0 means none/no speech.
    Speech segments with speaker labels like ``character1`` map to 1, etc. Sound
    segments and no-speech text map to 0.
    """
    speaker_ids = torch.zeros(audio_seq_len, dtype=torch.long, device=device)
    if not audio_segments:
        return speaker_ids

    for seg in audio_segments:
        kind = str(seg.get("kind", "speech")).lower()
        text = seg.get("text")
        speaker = seg.get("speaker_or_source")
        if kind != "speech" or is_no_speech_text(text):
            active_id = 0
        else:
            active_id = speaker_label_to_id(str(speaker) if speaker is not None else None, max_speakers=max_speakers)

        try:
            start_s = float(seg.get("start", 0.0))
            end_s = float(seg.get("end", 0.0))
        except (TypeError, ValueError):
            continue

        start_idx = max(0, min(audio_seq_len, int(math.floor(start_s / token_duration_s))))
        end_idx = max(0, min(audio_seq_len, int(math.ceil(end_s / token_duration_s))))
        if end_idx > start_idx:
            speaker_ids[start_idx:end_idx] = active_id

    return speaker_ids


def build_batched_active_speaker_ids(
    batch_audio_segments: Sequence[Sequence[dict[str, Any]]],
    audio_seq_len: int,
    device: torch.device | str,
    max_speakers: int = 8,
    token_duration_s: float = 0.04,
) -> torch.Tensor:
    ids = [
        build_active_speaker_ids_from_segments(
            segments,
            audio_seq_len=audio_seq_len,
            device=device,
            max_speakers=max_speakers,
            token_duration_s=token_duration_s,
        )
        for segments in batch_audio_segments
    ]
    if not ids:
        return torch.zeros(0, audio_seq_len, dtype=torch.long, device=device)
    return torch.stack(ids, dim=0)
