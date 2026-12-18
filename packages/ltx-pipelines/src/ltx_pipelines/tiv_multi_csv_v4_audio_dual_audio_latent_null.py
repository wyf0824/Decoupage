# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
"""
Multi-shot sparse-attention inference pipeline for the audio sparse-self/cross ablation.

Differences from tiv_multi_csv_v3.py:
  - Adds use_av_mask_cross_attention: temporal-overlap mask for audio-video cross-attention.
    Each video shot only attends to audio segments that overlap with it in time (and vice versa).
    Mirrors the training-side use_av_mask_cross_attention flag in ltx_av_16.yaml.
  - Adds per-modality sparse self-attention switches so video self-attention can stay full
    while audio self-attention remains segment-sparse.

Attention mask behaviour:
  use_sparse_self_attention=True       → default sparse self-attn for video/audio
  use_video_sparse_self_attention=False → force video self-attn full
  use_video_first_frame_summary_attention=True
                                         → HoloCine-style video self-attn:
                                           own shot + every shot's first latent frame
  use_audio_sparse_self_attention=True  → keep audio self-attn segment-sparse
  use_sparse_cross_attention=True       → video/audio text cross-attn per shot/segment
  use_av_mask_cross_attention=True      → a2v/v2a cross-attn time-overlap mask
  use_av_mask_cross_attention=False     → a2v/v2a full (no mask)
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import replace as dataclass_replace

import pandas as pd
import torch
from tqdm import tqdm

from ltx_core.components.diffusion_steps import EulerDiffusionStep
from ltx_core.components.guiders import (
    MultiModalGuider,
    MultiModalGuiderFactory,
    MultiModalGuiderParams,
    create_multimodal_guider_factory,
)
from ltx_core.components.noisers import GaussianNoiser
from ltx_core.components.protocols import DiffusionStepProtocol
from ltx_core.components.schedulers import LTX2Scheduler
from ltx_core.loader import LoraPathStrengthAndSDOps
from ltx_core.model.audio_vae import decode_audio as vae_decode_audio
from ltx_core.model.video_vae import decode_video as vae_decode_video
from ltx_core.model.transformer.modality import Modality
from ltx_core.quantization import QuantizationPolicy
from ltx_core.types import Audio, LatentState, VideoPixelShape
from ltx_pipelines.utils import (
    ModelLedger,
    assert_resolution,
    cleanup_memory,
    combined_image_conditionings,
    denoise_audio_video,
    encode_prompts,
    euler_denoising_loop,
    get_device,
    multi_modal_guider_factory_denoising_func,
)
from ltx_pipelines.a2v_attention_recorder import A2VAttentionRecorder, position_centers
from ltx_pipelines.latent_artifacts import save_latent_bundle
from ltx_pipelines.utils.args import ImageConditioningInput, default_1_stage_arg_parser, detect_checkpoint_path
from ltx_pipelines.utils.constants import detect_params
from ltx_pipelines.utils.helpers import modality_from_latent_state, post_process_latent
from ltx_pipelines.utils.media_io import encode_video
from ltx_pipelines.utils.types import PipelineComponents

from ltx_core.text_encoders.gemma import convert_to_additive_mask
from ltx_core.guidance.perturbations import (
    BatchedPerturbationConfig,
    Perturbation,
    PerturbationConfig,
    PerturbationType,
)
from ltx_trainer.audio_speaker_conditioning import (
    build_active_speaker_ids_from_segments,
    is_no_speech_text,
)
from ltx_trainer.shot_attention import (
    audio_shot_boundaries,
    build_av_cross_attn_mask,
    build_cross_attn_mask_from_batch,
    build_holocine_first_frame_self_attn_mask,
    build_shifted_pair_cross_attn_mask,
    build_shot_self_attn_mask,
    video_shot_boundaries,
)
from ltx_trainer.shot_caption_parser import parse_prompt
from ltx_trainer.visible_speaker_conditioning import (
    apply_visible_role_intervention,
    build_active_visible_speaker_conditioning,
    build_visible_role_mask,
    visible_role_records_from_prompt,
    visible_speech_state_from_ids,
)

device = get_device()

# Perturbations to skip all AV cross-attention in every transformer block
_SKIP_AV_CROSS_PERTURBATIONS = [
    Perturbation(type=PerturbationType.SKIP_A2V_CROSS_ATTN, blocks=None),
    Perturbation(type=PerturbationType.SKIP_V2A_CROSS_ATTN, blocks=None),
]


def _build_counterfactual_no_speech_prompt(prompt: str) -> str:
    """Keep visual/sound text, but replace every speech segment with <NO SPEECH>."""
    speech_header = re.search(r"(?m)^\[SPEECH\]\s*$", prompt)
    if speech_header is None:
        raise ValueError("Counterfactual <NO SPEECH> routing requires a [SPEECH] section")
    suffix = prompt[speech_header.end():]
    sound_header = re.search(r"(?m)^\[SOUND\]\]?\s*$", suffix)
    speech_end = speech_header.end() + (sound_header.start() if sound_header else len(suffix))
    speech_body = prompt[speech_header.end():speech_end]

    replaced_segments = 0
    rewritten_lines: list[str] = []
    for line in speech_body.splitlines():
        stripped = line.strip()
        if stripped.startswith("[global caption]"):
            indent = line[: len(line) - len(line.lstrip())]
            rewritten_lines.append(f"{indent}[global caption] <NO SPEECH>")
            continue
        match = re.match(
            r"^(\s*\[[0-9.]+\s*-\s*[0-9.]+\])(?:\[[^\]]+\])?.*$",
            line,
        )
        if match:
            rewritten_lines.append(f"{match.group(1)} <NO SPEECH>")
            replaced_segments += 1
        else:
            rewritten_lines.append(line)
    if replaced_segments == 0:
        raise ValueError("Counterfactual <NO SPEECH> prompt found no timed speech segments")

    rewritten_body = "\n".join(rewritten_lines)
    return prompt[: speech_header.end()] + rewritten_body + "\n" + prompt[speech_end:]


# ─────────────────────────────────────────────────────────────────────────────
#  Segmented prompt encoding (matches training exactly)
# ─────────────────────────────────────────────────────────────────────────────

def _encode_segmented_prompt(
    prompt: str,
    model_ledger,
    device: torch.device,
    dtype: torch.dtype,
    max_length: int = 1024,
    include_speech: bool = True,
    include_sound: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict, int]:
    """
    Encode prompt with ONE Gemma forward pass (v3, HoloCine-style joint encoding).

    Steps:
      1. Build full flat text + track char spans per segment.
      2. Get token spans via offset_mapping (raw HF tokenizer, no Gemma call).
      3. ONE text_encoder.encode(full_text) forward pass.
      4. feature_extractor on full sequence.
      5. Slice valid tokens per segment.
      6. Concatenate + left-pad + connector (Block 3).

    Returns:
        video_embeds      : [1, max_length, D_video]
        audio_embeds      : [1, max_length, D_audio]
        text_boundaries   : {"global": (s,e), "shots": [...], "audio": [...]}
        text_total_valid  : number of real tokens (registers start here)
    """
    parsed = parse_prompt(prompt)

    # ── 1. Build ordered segment list + char spans ────────────────────────────
    #   Order matches training (process_captions3.py _build_full_text):
    #     vision_global → shot locals → speech_global → sound_global → audio locals
    parts: list[str] = []
    char_spans: dict[str, tuple[int, int]] = {}
    seg_labels: list[str] = []

    def _pos() -> int:
        return sum(len(p) + 1 for p in parts)

    def _add(label: str, text: str) -> None:
        s = _pos()
        e = s + len(text)
        char_spans[label] = (s, e)
        seg_labels.append(label)
        parts.append(text)

    if parsed.global_vision and parsed.global_vision.strip():
        _add("global_vision", f"[VISION][global caption] {parsed.global_vision.strip()}")
    for shot in parsed.vision_shots:
        if shot.local_caption and shot.local_caption.strip():
            _add(f"shot_{shot.shot_id}", f"[shot {shot.shot_id}] {shot.local_caption.strip()}")
    if include_speech and parsed.global_speech and parsed.global_speech.strip():
        _add("global_speech", f"[SPEECH][global caption] {parsed.global_speech.strip()}")
    if include_sound and parsed.global_sound and parsed.global_sound.strip():
        _add("global_sound", f"[SOUND][global caption] {parsed.global_sound.strip()}")
    for audio_idx, seg in enumerate(parsed.audio_segments):
        if seg.kind in ("speech", "sound") and seg.text:
            text = f"[{seg.speaker_or_source}] {seg.text}" if seg.speaker_or_source else seg.text
            _add(f"audio_{audio_idx}", text)

    full_text = " ".join(parts)

    # ── 2. Token spans via offset_mapping (NO Gemma call yet) ────────────────
    text_encoder = model_ledger.text_encoder()
    hf_tok = text_encoder.tokenizer.tokenizer  # raw HuggingFace GemmaTokenizerFast
    enc = hf_tok(full_text, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=True)
    offsets = enc["offset_mapping"][0].tolist()

    tok_spans: dict[str, tuple[int, int]] = {}
    for name, (cs, ce) in char_spans.items():
        idxs = [i for i, (a, b) in enumerate(offsets) if a != b and b > cs and a < ce]
        if idxs:
            tok_spans[name] = (min(idxs), max(idxs) + 1)

    # ── 3. ONE Gemma forward pass ─────────────────────────────────────────────
    embeddings_processor = model_ledger.gemma_embeddings_processor()

    with torch.inference_mode():
        hidden_states, attn_mask = text_encoder.encode(full_text, padding_side="left")
        video_feats, audio_feats = embeddings_processor.feature_extractor(
            hidden_states, attn_mask, "left"
        )

    valid_len = int(attn_mask[0].sum().item())
    vv = video_feats[0, -valid_len:].cpu()   # [N_tokens, D_video]
    va = audio_feats[0, -valid_len:].cpu() if audio_feats is not None else None

    # ── 4. Slice per segment + compute boundaries ─────────────────────────────
    #   Concatenation order must match training (load_all_shots_with_boundaries):
    #     global_vision + global_speech + global_sound → shots → audio_locals
    #   Note: Gemma encoding order is different (vision → shots → speech → sound → audio)
    #   but after slicing, we re-order the slices to match training concatenation.
    video_parts: list[torch.Tensor] = []
    audio_parts: list[torch.Tensor | None] = []
    seg_lengths_out: list[int] = []
    seg_labels_out: list[str] = []

    concat_order = (
        [l for l in seg_labels if l.startswith("global")]
        + [l for l in seg_labels if l.startswith("shot_")]
        + [l for l in seg_labels if l.startswith("audio_")]
    )

    for lbl in concat_order:
        if lbl not in tok_spans:
            continue
        ts, te = tok_spans[lbl]
        seg_v = vv[ts:te]
        seg_a = va[ts:te] if va is not None else None
        if seg_v.shape[0] == 0:
            continue
        video_parts.append(seg_v)
        audio_parts.append(seg_a)
        seg_lengths_out.append(seg_v.shape[0])
        seg_labels_out.append(lbl)

    del text_encoder, embeddings_processor
    cleanup_memory()

    # ── 5. Concatenate + boundary tracking (identical to v2) ─────────────────
    video_cat = torch.cat(video_parts, dim=0)
    has_audio = any(p is not None for p in audio_parts)
    audio_cat = torch.cat([p for p in audio_parts if p is not None], dim=0) if has_audio else None

    total_content = video_cat.shape[0]
    trunc_drop = max(0, total_content - max_length)

    global_start: int | None = None
    global_end:   int | None = None
    shot_ranges:  list[tuple[int, int]] = []
    audio_ranges: list[tuple[int, int]] = []
    cursor = 0
    for label, length in zip(seg_labels_out, seg_lengths_out):
        adj_s = min(max(0, cursor - trunc_drop), max_length)
        adj_e = min(max(0, cursor + length - trunc_drop), max_length)
        if label.startswith("global"):
            if global_start is None:
                global_start = adj_s
            global_end = adj_e
        elif label.startswith("shot_"):
            shot_ranges.append((adj_s, adj_e))
        elif label.startswith("audio_"):
            idx = int(label.split("_")[1])
            while len(audio_ranges) <= idx:
                audio_ranges.append((0, 0))
            audio_ranges[idx] = (adj_s, adj_e)
        cursor += length

    text_total_valid = min(total_content, max_length)
    text_boundaries = {
        "global": (global_start or 0, global_end or 0),
        "shots":  shot_ranges,
        "audio":  audio_ranges,
    }

    # ── 6. Left-pad + Block 3 connector ──────────────────────────────────────
    pad_len = max(0, max_length - total_content)
    D_v = video_cat.shape[1]
    video_padded = torch.cat([torch.zeros(pad_len, D_v), video_cat[-max_length:]], dim=0)
    if audio_cat is not None:
        D_a = audio_cat.shape[1]
        audio_padded = torch.cat([torch.zeros(pad_len, D_a), audio_cat[-max_length:]], dim=0)
    else:
        audio_padded = None

    valid_tokens = min(total_content, max_length)
    attn_mask_out = torch.cat([
        torch.zeros(max_length - valid_tokens, dtype=torch.long),
        torch.ones(valid_tokens, dtype=torch.long),
    ], dim=0).unsqueeze(0).to(device=device)

    video_padded = video_padded.unsqueeze(0).to(device=device, dtype=dtype)
    audio_padded = audio_padded.unsqueeze(0).to(device=device, dtype=dtype) if audio_padded is not None else None

    embeddings_processor = model_ledger.gemma_embeddings_processor()
    additive_mask = convert_to_additive_mask(attn_mask_out, dtype)
    with torch.inference_mode():
        video_embeds, audio_embeds, _ = embeddings_processor.create_embeddings(
            video_padded, audio_padded, additive_mask
        )
    del embeddings_processor
    cleanup_memory()

    return video_embeds, audio_embeds, text_boundaries, text_total_valid


def _build_prompt_visible_speech_state(
    *,
    prompt: str,
    shot_cut_frames: list[int],
    video_positions: torch.Tensor,
    num_latent_frames: int,
    height: int,
    width: int,
    max_speakers: int,
    intervention: str = "matched",
) -> torch.Tensor:
    """Build the training-equivalent visible-speech state, with an optional counterfactual override."""
    parsed = parse_prompt(prompt)
    visible_role_records = visible_role_records_from_prompt(
        prompt,
        max_speakers=max_speakers,
    )
    if not visible_role_records:
        raise ValueError("Visible-speech state conditioning requires at least one visual shot")

    audio_segments = [
        {
            "kind": segment.kind,
            "start": segment.start,
            "end": segment.end,
            "speaker_or_source": segment.speaker_or_source,
            "text": segment.text,
        }
        for segment in parsed.audio_segments
    ]
    visible_speaker_ids, _ = build_active_visible_speaker_conditioning(
        batch_audio_segments=[audio_segments],
        batch_visible_roles=[visible_role_records],
        batch_shot_ids=[[record["shot_id"] for record in visible_role_records]],
        batch_shot_cut_frames=[shot_cut_frames],
        video_positions=video_positions[:1],
        num_latent_frames=num_latent_frames,
        height=height,
        width=width,
        max_speakers=max_speakers,
    )
    state = visible_speech_state_from_ids(visible_speaker_ids, dtype=video_positions.dtype)
    if intervention == "all_quiet":
        return torch.zeros_like(state)
    if intervention == "all_speech":
        return torch.ones_like(state)
    if intervention != "matched":
        raise ValueError(f"Unsupported visible-speech state intervention: {intervention}")
    return state


def _build_prompt_offscreen_speech_gate(
    *,
    prompt: str,
    shot_cut_frames: list[int],
    video_positions: torch.Tensor,
    num_latent_frames: int,
    height: int,
    width: int,
    max_speakers: int,
) -> torch.Tensor:
    """Return active-speech tokens whose speaker is not visibly matched.

    Speech activity is independent of character identity, so identity-less
    sources such as [bg] are routed while true silence remains native.
    """
    parsed = parse_prompt(prompt)
    visible_role_records = visible_role_records_from_prompt(
        prompt,
        max_speakers=max_speakers,
    )
    if not visible_role_records:
        raise ValueError("A2V semantic-null routing requires at least one visual shot")
    audio_segments = [
        {
            "kind": segment.kind,
            "start": segment.start,
            "end": segment.end,
            "speaker_or_source": segment.speaker_or_source,
            "text": segment.text,
        }
        for segment in parsed.audio_segments
    ]
    visible_speaker_ids, _ = build_active_visible_speaker_conditioning(
        batch_audio_segments=[audio_segments],
        batch_visible_roles=[visible_role_records],
        batch_shot_ids=[[record["shot_id"] for record in visible_role_records]],
        batch_shot_cut_frames=[shot_cut_frames],
        video_positions=video_positions[:1],
        num_latent_frames=num_latent_frames,
        height=height,
        width=width,
        max_speakers=max_speakers,
    )

    token_starts = video_positions[0, 0, :, 0]
    token_ends = video_positions[0, 0, :, 1]
    token_durations = (token_ends - token_starts).clamp_min(
        torch.finfo(video_positions.dtype).eps
    )
    speech_active = torch.zeros_like(token_starts, dtype=torch.bool)
    for segment in audio_segments:
        if str(segment.get("kind", "speech")).lower() != "speech":
            continue
        if is_no_speech_text(segment.get("text")):
            continue
        try:
            start = float(segment.get("start", 0.0))
            end = float(segment.get("end", 0.0))
        except (TypeError, ValueError):
            continue
        if end <= start:
            continue
        overlap = (
            torch.minimum(token_ends, token_ends.new_tensor(end))
            - torch.maximum(token_starts, token_starts.new_tensor(start))
        ).clamp_min(0)
        speech_active |= overlap / token_durations >= 0.5

    return (
        speech_active.unsqueeze(0) & visible_speaker_ids.eq(0)
    ).to(dtype=video_positions.dtype)


def _limit_offscreen_speech_gate_temporal_dose(
    route_gate: torch.Tensor,
    video_positions: torch.Tensor,
    *,
    transition_guard_seconds: float = 0.0,
    max_route_seconds: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """Shrink off-screen route spans away from boundaries and cap total exposure.

    The cap is shared proportionally across all surviving contiguous spans, and
    every span is contracted around its temporal centre. Partial latent bins use
    a fractional gate, so the reported effective seconds match the configured
    continuous-time budget instead of depending on latent-frame rounding.
    """
    if route_gate.ndim != 2 or route_gate.shape[0] != 1:
        raise ValueError("Temporal route-dose limiting expects route_gate shape (1, tokens)")
    if video_positions.ndim != 4 or video_positions.shape[0] != 1:
        raise ValueError(
            "Temporal route-dose limiting expects video_positions shape (1, 3, tokens, 2)"
        )
    if route_gate.shape[1] != video_positions.shape[2]:
        raise ValueError("route_gate and video_positions must describe the same video tokens")
    if not math.isfinite(transition_guard_seconds) or transition_guard_seconds < 0:
        raise ValueError("transition_guard_seconds must be finite and non-negative")
    if not math.isfinite(max_route_seconds) or max_route_seconds < 0:
        raise ValueError("max_route_seconds must be finite and non-negative")

    gate_cpu = route_gate.detach().float().cpu()
    intervals_cpu = video_positions[0, 0].detach().float().cpu()
    if not torch.isfinite(gate_cpu).all() or torch.any((gate_cpu < 0) | (gate_cpu > 1)):
        raise ValueError("route_gate must be finite and lie in [0, 1]")

    grouped: dict[tuple[float, float], list[int]] = {}
    for token_index, interval in enumerate(intervals_cpu):
        start, end = float(interval[0]), float(interval[1])
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValueError(f"Invalid video token interval [{start}, {end}]")
        grouped.setdefault((start, end), []).append(token_index)

    slots: list[tuple[float, float, float, list[int]]] = []
    for (start, end), token_indices in sorted(grouped.items()):
        values = gate_cpu[0, token_indices]
        if not torch.allclose(values, values[:1].expand_as(values), atol=1e-6, rtol=0):
            raise ValueError(
                "All spatial tokens in one latent-time bin must share a route gate"
            )
        slots.append((start, end, float(values[0]), token_indices))

    raw_route_seconds = sum((end - start) * value for start, end, value, _ in slots)
    total_seconds = sum(end - start for start, end, _, _ in slots)
    active_runs: list[tuple[float, float]] = []
    for start, end, value, _ in slots:
        if value <= 0.5:
            continue
        if active_runs and start <= active_runs[-1][1] + 1e-6:
            active_runs[-1] = (active_runs[-1][0], max(active_runs[-1][1], end))
        else:
            active_runs.append((start, end))

    guarded_runs = [
        (start + transition_guard_seconds, end - transition_guard_seconds)
        for start, end in active_runs
        if end - start > 2 * transition_guard_seconds
    ]
    guarded_route_seconds = sum(end - start for start, end in guarded_runs)
    budget_scale = (
        min(1.0, max_route_seconds / guarded_route_seconds)
        if max_route_seconds > 0 and guarded_route_seconds > 0
        else 1.0
    )
    kept_runs: list[tuple[float, float]] = []
    for start, end in guarded_runs:
        centre = 0.5 * (start + end)
        half_width = 0.5 * (end - start) * budget_scale
        kept_runs.append((centre - half_width, centre + half_width))

    limited_cpu = torch.zeros_like(gate_cpu)
    for start, end, raw_value, token_indices in slots:
        if raw_value <= 0:
            continue
        duration = end - start
        overlap = sum(
            max(0.0, min(end, kept_end) - max(start, kept_start))
            for kept_start, kept_end in kept_runs
        )
        limited_cpu[0, token_indices] = raw_value * min(1.0, overlap / duration)

    limited_route_seconds = sum(
        (end - start) * float(limited_cpu[0, token_indices[0]])
        for start, end, _, token_indices in slots
    )
    stats: dict[str, float | int] = {
        "total_seconds": total_seconds,
        "raw_route_seconds": raw_route_seconds,
        "guarded_route_seconds": guarded_route_seconds,
        "limited_route_seconds": limited_route_seconds,
        "raw_route_fraction": raw_route_seconds / total_seconds if total_seconds else 0.0,
        "limited_route_fraction": limited_route_seconds / total_seconds if total_seconds else 0.0,
        "transition_guard_seconds": transition_guard_seconds,
        "max_route_seconds": max_route_seconds,
        "active_span_count": len(active_runs),
        "surviving_span_count": len(kept_runs),
    }
    return limited_cpu.to(device=route_gate.device, dtype=route_gate.dtype), stats


def _visible_speech_residual_gain(
    state: torch.Tensor,
    *,
    state1_gain: float,
    state0_gain: float,
) -> torch.Tensor:
    """Map the visible-speech state to a post-A2V residual gain."""
    if not math.isfinite(state1_gain):
        raise ValueError("state1_gain must be finite")
    if not math.isfinite(state0_gain):
        raise ValueError("state0_gain must be finite")
    if not torch.all((state >= 0) & (state <= 1)):
        raise ValueError("visible-speech state values must be in [0, 1]")
    return state * state1_gain + (1 - state) * state0_gain


def _visible_speech_query_temperature(
    state: torch.Tensor,
    *,
    state1_temperature: float,
    state0_temperature: float,
) -> torch.Tensor:
    """Map visible-speech state to a positive per-query A2V temperature."""
    temperatures = (state1_temperature, state0_temperature)
    if any(not math.isfinite(value) or value <= 0 for value in temperatures):
        raise ValueError("visible-speech query temperatures must be finite and positive")
    if not torch.all((state >= 0) & (state <= 1)):
        raise ValueError("visible-speech state values must be in [0, 1]")
    return state * state1_temperature + (1 - state) * state0_temperature


def _mix_three_state_modality_predictions(
    visible_prediction: torch.Tensor,
    native_prediction: torch.Tensor,
    null_prediction: torch.Tensor,
    visible_speech_state: torch.Tensor,
    offscreen_speech_gate: torch.Tensor,
) -> torch.Tensor:
    """Select visible-g, native-g=1, or null-g=0 predictions per video token."""
    if not (
        visible_prediction.shape == native_prediction.shape == null_prediction.shape
        and visible_prediction.ndim == 3
    ):
        raise ValueError("Three-state modality predictions must share shape (B, T, C)")

    def prediction_mask(mask: torch.Tensor, name: str) -> torch.Tensor:
        if mask.ndim != 2 or mask.shape[1] != visible_prediction.shape[1]:
            raise ValueError(f"{name} must have shape (1 or B, T)")
        if mask.shape[0] not in {1, visible_prediction.shape[0]}:
            raise ValueError(f"{name} batch must be one or match the prediction batch")
        mask = mask.to(device=visible_prediction.device, dtype=visible_prediction.dtype)
        if not torch.isfinite(mask).all() or torch.any((mask < 0) | (mask > 1)):
            raise ValueError(f"{name} must be finite and lie in [0, 1]")
        return mask.expand(visible_prediction.shape[0], -1).unsqueeze(-1)

    visible_mask = prediction_mask(visible_speech_state, "visible_speech_state")
    offscreen_mask = prediction_mask(offscreen_speech_gate, "offscreen_speech_gate")
    if torch.any(visible_mask + offscreen_mask > 1 + 1e-6):
        raise ValueError("Visible- and offscreen-speech masks must not overlap")
    silence_mask = (1.0 - visible_mask - offscreen_mask).clamp_min(0.0)
    return (
        visible_mask * visible_prediction
        + offscreen_mask * null_prediction
        + silence_mask * native_prediction
    )


def _parse_a2v_selective_temporal_heads(spec: str) -> dict[int, tuple[int, ...]]:
    """Parse ``block:h,h;block:h,h`` into a validated frozen head map."""
    result: dict[int, tuple[int, ...]] = {}
    if not spec.strip():
        return result
    for group in spec.split(";"):
        block_text, separator, heads_text = group.strip().partition(":")
        if not separator or not block_text or not heads_text:
            raise ValueError(f"Invalid selective temporal head group: {group!r}")
        block = int(block_text)
        heads = tuple(dict.fromkeys(int(value.strip()) for value in heads_text.split(",") if value.strip()))
        if block < 0 or not heads or any(head < 0 for head in heads):
            raise ValueError(f"Invalid selective temporal head group: {group!r}")
        if block in result:
            raise ValueError(f"Duplicate selective temporal block: {block}")
        result[block] = heads
    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Custom denoising function with sparse attention masks
# ─────────────────────────────────────────────────────────────────────────────

def _counterfactual_route_weight(
    step_index: int,
    *,
    start_step: int,
    ramp_steps: int,
    maximum: float,
) -> float:
    """Return a late-step route weight with an optional smoothstep ramp."""
    if step_index < start_step:
        return 0.0
    if ramp_steps <= 1:
        return maximum
    if step_index >= start_step + ramp_steps:
        return maximum
    progress = (step_index - start_step) / (ramp_steps - 1)
    smooth = progress * progress * (3.0 - 2.0 * progress)
    return maximum * smooth


def _remove_per_time_spatial_mean(
    delta: torch.Tensor,
    video_positions: torch.Tensor,
) -> torch.Tensor:
    """Remove each latent time slice's spatially common prediction component."""
    positions = position_centers(video_positions)
    if delta.shape[0] != 1 or positions.shape[0] != 1:
        raise ValueError("Local counterfactual routing currently requires batch size 1")
    if positions.shape[-1] != delta.shape[1]:
        raise ValueError(
            f"Video position/token mismatch: positions={positions.shape[-1]} tokens={delta.shape[1]}"
        )
    _, time_index = torch.unique(
        positions[0, 0].to(device=delta.device),
        sorted=True,
        return_inverse=True,
    )
    time_count = int(time_index.max().item()) + 1
    working_delta = delta.float()
    sums = torch.zeros(
        time_count,
        delta.shape[-1],
        device=delta.device,
        dtype=torch.float32,
    )
    sums.index_add_(0, time_index, working_delta[0])
    counts = torch.bincount(time_index, minlength=time_count).float().unsqueeze(-1)
    spatial_mean = (sums / counts.clamp_min(1)).index_select(0, time_index).unsqueeze(0)
    return (working_delta - spatial_mean).to(delta.dtype)

def _sparse_multi_modal_guider_factory_denoising_func(
    video_guider_factory: MultiModalGuiderFactory,
    audio_guider_factory: MultiModalGuiderFactory | None,
    v_context: torch.Tensor,
    a_context: torch.Tensor,
    transformer,
    video_self_attn_mask: torch.Tensor | None,
    audio_self_attn_mask: torch.Tensor | None,
    video_context_mask: torch.Tensor | None,
    audio_context_mask: torch.Tensor | None,
    av_cross_mask: torch.Tensor | None = None,
    audio_speaker_ids: torch.Tensor | None = None,
    video_visible_role_mask: torch.Tensor | None = None,
    video_visible_speech_state_factory: Callable[[torch.Tensor], torch.Tensor] | None = None,
    video_a2v_null_route_gate_factory: Callable[[torch.Tensor], torch.Tensor] | None = None,
    visible_speech_state1_gain: float = 1.0,
    visible_speech_state0_gain: float = 1.0,
    visible_speech_state1_temperature: float = 1.0,
    visible_speech_state0_temperature: float = 1.0,
    visible_speech_null_blend_beta: float = 0.0,
    visible_speech_counterfactual_noav_route: bool = False,
    counterfactual_audio_prompt_context: torch.Tensor | None = None,
    counterfactual_audio_context_mask: torch.Tensor | None = None,
    visible_speech_counterfactual_route_start_step: int = 0,
    visible_speech_counterfactual_route_ramp_steps: int = 0,
    visible_speech_counterfactual_route_lambda: float = 1.0,
    visible_speech_counterfactual_local_delta: bool = False,
    visible_speech_counterfactual_spatial_prior_power: float = 1.0,
    visible_speech_temporal_null: bool = False,
    skip_av_cross: bool = False,
    skip_v2a_cross_only: bool = False,
    a2v_null_kv_modality_guidance: bool = False,
    a2v_null_kv_three_state_guidance: bool = False,
    a2v_attention_recorder: A2VAttentionRecorder | None = None,
):
    """
    Wraps multi_modal_guider_factory_denoising_func to inject attention masks
    into every Modality created during denoising.

    Any mask that is None is left untouched (full attention for that component).
    av_cross_mask: (1, 1, T_video, T_audio) stored on audio Modality.
                   Transformer uses it directly for a2v and transposed for v2a.
    skip_av_cross: When True, SKIP_A2V + SKIP_V2A perturbations are merged
                   into existing perturbations so the transformer skips the
                   entire Q/K/V projection in AV cross-attn layers, saving compute.
                   Text cross-attention is completely unaffected.
    """
    use_a2v_residual_gain = not (
        math.isclose(visible_speech_state1_gain, 1.0)
        and math.isclose(visible_speech_state0_gain, 1.0)
    )
    if use_a2v_residual_gain and video_visible_speech_state_factory is None:
        raise ValueError("Non-neutral visible-speech gains require visible-speech state conditioning")
    use_a2v_query_temperature = not (
        math.isclose(visible_speech_state1_temperature, 1.0)
        and math.isclose(visible_speech_state0_temperature, 1.0)
    )
    if use_a2v_query_temperature and video_visible_speech_state_factory is None:
        raise ValueError("Non-neutral visible-speech temperatures require visible-speech state conditioning")
    if not math.isfinite(visible_speech_null_blend_beta) or visible_speech_null_blend_beta < 0:
        raise ValueError("visible_speech_null_blend_beta must be finite and non-negative")
    if visible_speech_null_blend_beta > 0 and video_visible_speech_state_factory is None:
        raise ValueError("Visible-speech null blending requires visible-speech state conditioning")
    if visible_speech_counterfactual_noav_route and video_visible_speech_state_factory is None:
        raise ValueError(
            "Counterfactual no-AV routing requires visible-speech state conditioning"
        )
    if counterfactual_audio_prompt_context is not None and not visible_speech_counterfactual_noav_route:
        raise ValueError(
            "Counterfactual audio-prompt context requires counterfactual routing"
        )
    if visible_speech_counterfactual_noav_route and skip_av_cross:
        raise ValueError(
            "Counterfactual no-AV routing requires native AV to remain enabled"
        )
    if visible_speech_counterfactual_noav_route and visible_speech_null_blend_beta > 0:
        raise ValueError(
            "Counterfactual no-AV routing cannot be combined with prediction null blending"
        )
    if visible_speech_counterfactual_route_start_step < 0:
        raise ValueError("Counterfactual route start step must be non-negative")
    if visible_speech_counterfactual_route_ramp_steps < 0:
        raise ValueError("Counterfactual route ramp steps must be non-negative")
    if (
        not math.isfinite(visible_speech_counterfactual_route_lambda)
        or visible_speech_counterfactual_route_lambda < 0
    ):
        raise ValueError("Counterfactual route lambda must be finite and non-negative")
    if (
        not math.isfinite(visible_speech_counterfactual_spatial_prior_power)
        or visible_speech_counterfactual_spatial_prior_power <= 0
    ):
        raise ValueError("Counterfactual spatial-prior power must be finite and positive")
    if visible_speech_counterfactual_local_delta and a2v_attention_recorder is None:
        raise ValueError("Local counterfactual routing requires an A2V attention recorder")
    if visible_speech_temporal_null and video_visible_speech_state_factory is None:
        raise ValueError("Visible-speech temporal null requires visible-speech state conditioning")
    if a2v_null_kv_three_state_guidance and not a2v_null_kv_modality_guidance:
        raise ValueError("Three-state modality guidance requires null-K/V modality guidance")
    if a2v_null_kv_three_state_guidance and video_a2v_null_route_gate_factory is None:
        raise ValueError(
            "Three-state modality guidance requires an offscreen-speech route gate"
        )

    class _SparseTransformerWrapper:
        def __init__(
            self,
            real_transformer,
            *,
            force_skip_av_cross: bool = False,
            force_skip_v2a_cross: bool = False,
            force_audio_context: torch.Tensor | None = None,
            force_audio_context_mask: torch.Tensor | None = None,
        ):
            self._t = real_transformer
            self._force_skip_av_cross = force_skip_av_cross
            self._force_skip_v2a_cross = force_skip_v2a_cross
            self._force_audio_context = force_audio_context
            self._force_audio_context_mask = force_audio_context_mask
            self._force_audio_context_logged = False
            self._visible_speech_state: torch.Tensor | None = None
            self._a2v_null_route_gate: torch.Tensor | None = None
            self._video_positions: torch.Tensor | None = None
            self._state_null_blend_logged = False
            self._null_modality_call_count = 0

        def __call__(self, video: Modality, audio: Modality, perturbations=None):
            null_modality_guidance_call = False
            if a2v_null_kv_modality_guidance and perturbations is not None:
                def has_full_skip(config, perturbation_type):
                    return any(
                        item.type == perturbation_type and item.blocks is None
                        for item in (config.perturbations or [])
                    )

                null_modality_guidance_call = all(
                    has_full_skip(config, PerturbationType.SKIP_A2V_CROSS_ATTN)
                    and has_full_skip(config, PerturbationType.SKIP_V2A_CROSS_ATTN)
                    for config in perturbations.perturbations
                )
            if video is not None and video.enabled:
                if self._video_positions is None:
                    self._video_positions = video.positions
                if video_visible_speech_state_factory is not None:
                    if self._visible_speech_state is None:
                        self._visible_speech_state = video_visible_speech_state_factory(video.positions)
                        if video_a2v_null_route_gate_factory is not None:
                            self._a2v_null_route_gate = video_a2v_null_route_gate_factory(video.positions)
                        state = self._visible_speech_state
                        print(
                            "[visible-speech-state] "
                            f"tokens={state.shape[1]} "
                            f"speaking={int((state > 0.5).sum().item())} "
                            f"quiet={int((state <= 0.5).sum().item())}"
                        )
                        if self._a2v_null_route_gate is not None:
                            route_gate = self._a2v_null_route_gate
                            print(
                                "[a2v-semantic-null-route] "
                                f"tokens={route_gate.shape[1]} "
                                f"null_kv={int((route_gate > 0.5).sum().item())} "
                                f"native_kv={int((route_gate <= 0.5).sum().item())}"
                            )
                    visible_speech_state = self._visible_speech_state.expand(
                        video.latent.shape[0],
                        -1,
                    )
                    a2v_null_route_gate = (
                        self._a2v_null_route_gate.expand(video.latent.shape[0], -1)
                        if self._a2v_null_route_gate is not None
                        else None
                    )
                    if null_modality_guidance_call:
                        a2v_null_route_gate = torch.ones_like(visible_speech_state)
                    a2v_residual_gate = (
                        _visible_speech_residual_gain(
                            visible_speech_state,
                            state1_gain=visible_speech_state1_gain,
                            state0_gain=visible_speech_state0_gain,
                        )
                        if use_a2v_residual_gain else None
                    )
                    a2v_query_temperature = (
                        _visible_speech_query_temperature(
                            visible_speech_state,
                            state1_temperature=visible_speech_state1_temperature,
                            state0_temperature=visible_speech_state0_temperature,
                        )
                        if use_a2v_query_temperature else None
                    )
                    a2v_temporal_null_mask = (
                        visible_speech_state < 0.5 if visible_speech_temporal_null else None
                    )
                else:
                    visible_speech_state = None
                    a2v_null_route_gate = None
                    a2v_residual_gate = None
                    a2v_query_temperature = None
                    a2v_temporal_null_mask = None
                video = dataclass_replace(
                    video,
                    context_mask=video_context_mask,
                    attention_mask=video_self_attn_mask,
                    visible_role_mask=video_visible_role_mask,
                    visible_speech_state=visible_speech_state,
                    a2v_null_route_gate=a2v_null_route_gate,
                    a2v_residual_gate=a2v_residual_gate,
                    a2v_query_temperature=a2v_query_temperature,
                    a2v_temporal_null_mask=a2v_temporal_null_mask,
                )
            if audio is not None and audio.enabled:
                use_forced_audio_context = (
                    self._force_audio_context is not None and audio.context is a_context
                )
                audio = dataclass_replace(
                    audio,
                    context=(self._force_audio_context if use_forced_audio_context else audio.context),
                    context_mask=(
                        self._force_audio_context_mask
                        if use_forced_audio_context
                        else audio_context_mask
                    ),
                    attention_mask=audio_self_attn_mask,
                    av_cross_mask=av_cross_mask,
                    speaker_ids=audio_speaker_ids,
                )
                if use_forced_audio_context and not self._force_audio_context_logged:
                    print("[counterfactual-audio-prompt] positive/STG audio context=<NO SPEECH>")
                    self._force_audio_context_logged = True

            extra_av_perturbations = []
            if skip_av_cross or self._force_skip_av_cross:
                extra_av_perturbations = list(_SKIP_AV_CROSS_PERTURBATIONS)
            elif skip_v2a_cross_only or self._force_skip_v2a_cross:
                extra_av_perturbations = [
                    Perturbation(type=PerturbationType.SKIP_V2A_CROSS_ATTN, blocks=None)
                ]
            if extra_av_perturbations:
                if perturbations is None:
                    batch_size = video.latent.shape[0] if video is not None else audio.latent.shape[0]
                    perturbations = BatchedPerturbationConfig(
                        perturbations=[
                            PerturbationConfig(perturbations=list(extra_av_perturbations))
                            for _ in range(batch_size)
                        ]
                    )
                else:
                    merged = []
                    for pc in perturbations.perturbations:
                        existing = list(pc.perturbations) if pc.perturbations else []
                        existing.extend(extra_av_perturbations)
                        merged.append(PerturbationConfig(perturbations=existing))
                    perturbations = BatchedPerturbationConfig(perturbations=merged)

            if null_modality_guidance_call:
                perturbations = BatchedPerturbationConfig(
                    perturbations=[
                        PerturbationConfig(
                            perturbations=[
                                item
                                for item in (config.perturbations or [])
                                if item.type != PerturbationType.SKIP_A2V_CROSS_ATTN
                            ]
                        )
                        for config in perturbations.perturbations
                    ]
                )
                self._null_modality_call_count += 1
                print(
                    "[a2v-null-modality-guidance] "
                    f"call={self._null_modality_call_count} A2V=null_kv_all V2A=skip"
                )

            if a2v_attention_recorder is not None and not self._force_skip_av_cross:
                a2v_attention_recorder.begin_transformer_call(video, audio, perturbations)
            if not null_modality_guidance_call:
                return self._t(video=video, audio=audio, perturbations=perturbations)

            velocity_model = self._t.velocity_model
            velocity_model.activate_a2v_null_kv_routing(1.0)
            try:
                return self._t(video=video, audio=audio, perturbations=perturbations)
            finally:
                velocity_model.deactivate_a2v_null_kv_routing()

        def __getattr__(self, name):
            return getattr(self._t, name)

    wrapped_transformer = _SparseTransformerWrapper(transformer)
    counterfactual_transformer = None
    counterfactual_prediction_mixer = None
    if visible_speech_counterfactual_noav_route:
        counterfactual_transformer = _SparseTransformerWrapper(
            transformer,
            force_skip_av_cross=counterfactual_audio_prompt_context is None,
            force_audio_context=counterfactual_audio_prompt_context,
            force_audio_context_mask=counterfactual_audio_context_mask,
        )

        def counterfactual_prediction_mixer(
            native_prediction: torch.Tensor,
            noav_prediction: torch.Tensor,
            step_index: int,
        ) -> torch.Tensor:
            state = wrapped_transformer._visible_speech_state
            if state is None:
                raise RuntimeError(
                    "Visible-speech state was not initialized before counterfactual routing"
                )
            state_mask = state.to(
                device=native_prediction.device,
                dtype=native_prediction.dtype,
            ).unsqueeze(-1)
            state_mask = state_mask.expand(native_prediction.shape[0], -1, -1)
            quiet_mask = 1.0 - state_mask
            route_weight = _counterfactual_route_weight(
                step_index,
                start_step=visible_speech_counterfactual_route_start_step,
                ramp_steps=visible_speech_counterfactual_route_ramp_steps,
                maximum=visible_speech_counterfactual_route_lambda,
            )
            if route_weight == 0.0:
                mixed = native_prediction
            elif visible_speech_counterfactual_local_delta:
                if wrapped_transformer._video_positions is None:
                    raise RuntimeError("Video positions were not initialized before local routing")
                causal_delta = native_prediction - noav_prediction
                local_delta = _remove_per_time_spatial_mean(
                    causal_delta,
                    wrapped_transformer._video_positions,
                )
                spatial_prior = a2v_attention_recorder.spatial_contrast_prior(
                    step_index,
                    device=native_prediction.device,
                    dtype=native_prediction.dtype,
                    power=visible_speech_counterfactual_spatial_prior_power,
                )
                mixed = native_prediction - route_weight * quiet_mask * spatial_prior * local_delta
            else:
                mixed = native_prediction + route_weight * quiet_mask * (
                    noav_prediction - native_prediction
                )
            if not wrapped_transformer._state_null_blend_logged:
                quiet_mode = (
                    "CFG/STG(<NO SPEECH> audio prompt)"
                    if counterfactual_audio_prompt_context is not None else "CFG/STG(noAV)"
                )
                print(
                    "[visible-speech-counterfactual-route] "
                    f"native=CFG/STG(AV) quiet={quiet_mode} audio=native "
                    f"start_step={visible_speech_counterfactual_route_start_step} "
                    f"ramp_steps={visible_speech_counterfactual_route_ramp_steps} "
                    f"lambda={visible_speech_counterfactual_route_lambda} "
                    f"local_delta={visible_speech_counterfactual_local_delta} "
                    f"speaking={int((state > 0.5).sum().item())} "
                    f"quiet={int((state <= 0.5).sum().item())}"
                )
                wrapped_transformer._state_null_blend_logged = True
            if step_index in {
                visible_speech_counterfactual_route_start_step,
                visible_speech_counterfactual_route_start_step
                + max(visible_speech_counterfactual_route_ramp_steps - 1, 0),
            }:
                print(
                    "[visible-speech-counterfactual-route-step] "
                    f"step={step_index} weight={route_weight:.6f}"
                )
            return mixed

    video_prediction_mixer = None
    if a2v_null_kv_three_state_guidance:

        def video_prediction_mixer(
            video_guider: MultiModalGuider,
            cond: torch.Tensor,
            uncond_text: torch.Tensor | float,
            uncond_perturbed: torch.Tensor | float,
            uncond_modality: torch.Tensor | float,
        ) -> torch.Tensor:
            if not video_guider.do_isolated_modality_generation():
                raise ValueError(
                    "Three-state modality guidance requires --a2v-guidance-scale != 1"
                )
            state = wrapped_transformer._visible_speech_state
            offscreen_gate = wrapped_transformer._a2v_null_route_gate
            if state is None or offscreen_gate is None:
                raise RuntimeError(
                    "Three-state modality masks were not initialized before prediction mixing"
                )

            visible_prediction = video_guider.calculate(
                cond,
                uncond_text,
                uncond_perturbed,
                uncond_modality,
            )

            def prediction_at_modality_scale(scale: float) -> torch.Tensor:
                scaled_guider = dataclass_replace(
                    video_guider,
                    params=dataclass_replace(video_guider.params, modality_scale=scale),
                )
                return scaled_guider.calculate(
                    cond,
                    uncond_text,
                    uncond_perturbed,
                    uncond_modality,
                )

            native_prediction = prediction_at_modality_scale(1.0)
            null_prediction = prediction_at_modality_scale(0.0)
            mixed = _mix_three_state_modality_predictions(
                visible_prediction,
                native_prediction,
                null_prediction,
                state,
                offscreen_gate,
            )
            if not wrapped_transformer._state_null_blend_logged:
                silence = (state <= 0.5) & (offscreen_gate <= 0.5)
                print(
                    "[a2v-null-three-state-guidance] "
                    f"visible_g={video_guider.params.modality_scale} offscreen_g=0 silence_g=1 "
                    f"visible={int((state > 0.5).sum().item())} "
                    f"offscreen={int((offscreen_gate > 0.5).sum().item())} "
                    f"silence={int(silence.sum().item())}"
                )
                wrapped_transformer._state_null_blend_logged = True
            return mixed

    elif visible_speech_null_blend_beta > 0:

        def video_prediction_mixer(
            video_guider: MultiModalGuider,
            cond: torch.Tensor,
            uncond_text: torch.Tensor | float,
            uncond_perturbed: torch.Tensor | float,
            uncond_modality: torch.Tensor | float,
        ) -> torch.Tensor:
            if not video_guider.do_isolated_modality_generation():
                raise ValueError(
                    "Visible-speech null blending requires --a2v-guidance-scale != 1 "
                    "so the skip-A2V prediction is available"
                )
            state = wrapped_transformer._visible_speech_state
            if state is None:
                raise RuntimeError("Visible-speech state was not initialized before prediction mixing")

            native = video_guider.calculate(
                cond,
                uncond_text,
                uncond_perturbed,
                uncond_modality,
            )
            null_guider = dataclass_replace(
                video_guider,
                params=dataclass_replace(video_guider.params, modality_scale=0.0),
            )
            null_prediction = null_guider.calculate(
                cond,
                uncond_text,
                uncond_perturbed,
                uncond_modality,
            )
            quiet_mask = (1.0 - state).to(device=native.device, dtype=native.dtype).unsqueeze(-1)
            quiet_mask = quiet_mask.expand(native.shape[0], -1, -1)
            mixed = native + visible_speech_null_blend_beta * quiet_mask * (null_prediction - native)

            if not wrapped_transformer._state_null_blend_logged:
                print(
                    "[visible-speech-null-blend] "
                    f"beta={visible_speech_null_blend_beta} "
                    f"native_a2v_scale={video_guider.params.modality_scale} "
                    f"speaking={int((state > 0.5).sum().item())} "
                    f"quiet={int((state <= 0.5).sum().item())}"
                )
                wrapped_transformer._state_null_blend_logged = True
            return mixed

    return multi_modal_guider_factory_denoising_func(
        video_guider_factory=video_guider_factory,
        audio_guider_factory=audio_guider_factory,
        v_context=v_context,
        a_context=a_context,
        transformer=wrapped_transformer,
        video_prediction_mixer=video_prediction_mixer,
        video_counterfactual_transformer=counterfactual_transformer,
        video_counterfactual_prediction_mixer=counterfactual_prediction_mixer,
    )


def _scheduled_euler_denoising_loop(
    sigmas: torch.Tensor,
    video_state: LatentState,
    audio_state: LatentState,
    stepper: DiffusionStepProtocol,
    early_denoise_fn,
    late_denoise_fn,
    switch_ratio: float,
) -> tuple[LatentState, LatentState]:
    """Euler denoising with an early masked phase and a late full-attention phase."""
    num_steps = len(sigmas) - 1
    switch_step = max(0, min(num_steps, int(round(num_steps * switch_ratio))))
    for step_idx, _ in enumerate(tqdm(sigmas[:-1])):
        denoise_fn = early_denoise_fn if step_idx < switch_step else late_denoise_fn
        denoised_video, denoised_audio = denoise_fn(video_state, audio_state, sigmas, step_idx)

        denoised_video = post_process_latent(denoised_video, video_state.denoise_mask, video_state.clean_latent)
        denoised_audio = post_process_latent(denoised_audio, audio_state.denoise_mask, audio_state.clean_latent)

        video_state = dataclass_replace(
            video_state,
            latent=stepper.step(video_state.latent, denoised_video, sigmas, step_idx),
        )
        audio_state = dataclass_replace(
            audio_state,
            latent=stepper.step(audio_state.latent, denoised_audio, sigmas, step_idx),
        )

    return video_state, audio_state


# ─────────────────────────────────────────────────────────────────────────────
#  Pipeline class
# ─────────────────────────────────────────────────────────────────────────────

class TI2VidMultiShotPipeline:
    """
    Multi-shot text-to-video pipeline with independently controllable
    sparse self-attention and sparse cross-attention.
    """

    def __init__(
        self,
        checkpoint_path: str,
        gemma_root: str,
        loras: list[LoraPathStrengthAndSDOps],
        device: torch.device = device,
        quantization: QuantizationPolicy | None = None,
    ):
        self.dtype = torch.bfloat16
        self.device = device
        self.model_ledger = ModelLedger(
            dtype=self.dtype,
            device=device,
            checkpoint_path=checkpoint_path,
            gemma_root_path=gemma_root,
            loras=loras,
            quantization=quantization,
        )
        self.pipeline_components = PipelineComponents(
            dtype=self.dtype,
            device=device,
        )

    def __call__(  # noqa: PLR0913
        self,
        prompt: str,
        negative_prompt: str,
        seed: int,
        height: int,
        width: int,
        num_frames: int,
        frame_rate: float,
        num_inference_steps: int,
        video_guider_params: MultiModalGuiderParams | MultiModalGuiderFactory,
        audio_guider_params: MultiModalGuiderParams | MultiModalGuiderFactory,
        images: list[ImageConditioningInput],
        # ── Multi-shot inputs ────────────────────────────────────────────────
        shot_cut_frames: list[int] | None = None,
        audio_timestamps: list[float] | None = None,
        # ── Attention flags (independent) ────────────────────────────────────
        use_sparse_self_attention: bool = True,
        use_video_sparse_self_attention: bool | None = None,
        use_video_first_frame_summary_attention: bool = False,
        video_first_frame_summary_attention_mode: str = "bidirectional",
        video_first_frame_summary_previous_window_frames: int = 0,
        use_audio_sparse_self_attention: bool | None = None,
        use_sparse_cross_attention: bool = True,
        use_av_mask_cross_attention: bool = True,
        skip_av_cross_attention: bool = True,
        text_max_length: int = 1024,
        enhance_prompt: bool = False,
        # ── Shifted-pair per-head mask ───────────────────────────────────────
        enable_shifted_pair_head_mask: bool = False,
        shifted_pair_head_ratio: float = 0.5,
        keep_current_only_heads: bool = False,
        full_attention_heads: bool = False,
        full_attention_paired_mask: bool = False,
        shifted_pair_num_heads: int = 32,
        cross_attn_mask_value: float = -1e4,
        cross_attn_mask_schedule: str = "constant",
        cross_attn_mask_switch_ratio: float = 0.5,
        av_cross_attn_mask_schedule: str = "constant",
        av_cross_attn_mask_switch_ratio: float = 0.5,
        audio_self_attn_mask_schedule: str = "constant",
        audio_self_attn_mask_switch_ratio: float = 0.5,
        use_audio_speaker_conditioning: bool = False,
        use_audio_av_speaker_conditioning: bool = False,
        max_audio_speakers: int = 8,
        use_video_av_visible_role_set_conditioning: bool = False,
        video_visible_role_intervention: str = "normal",
        use_video_av_visible_speech_conditioning: bool = False,
        visible_speech_state_prompt: str | None = None,
        visible_speech_state_intervention: str = "matched",
        visible_speech_state1_gain: float = 1.0,
        visible_speech_state0_gain: float = 1.0,
        visible_speech_state1_temperature: float = 1.0,
        visible_speech_state0_temperature: float = 1.0,
        visible_speech_null_blend_beta: float = 0.0,
        visible_speech_counterfactual_noav_route: bool = False,
        visible_speech_counterfactual_no_speech_audio_prompt: bool = False,
        visible_speech_dual_audio_latent_route: bool = False,
        visible_speech_a2v_null_kv_route: bool = False,
        a2v_null_kv_transition_guard_seconds: float = 0.0,
        a2v_null_kv_max_route_seconds: float = 0.0,
        a2v_null_kv_modality_guidance: bool = False,
        a2v_null_kv_three_state_guidance: bool = False,
        visible_speech_counterfactual_route_start_step: int = 0,
        visible_speech_counterfactual_route_ramp_steps: int = 0,
        visible_speech_counterfactual_route_lambda: float = 1.0,
        visible_speech_counterfactual_local_delta: bool = False,
        visible_speech_counterfactual_spatial_prior_power: float = 1.0,
        a2v_dual_suffix_start_block: int = -1,
        visible_speech_temporal_null: bool = False,
        a2v_selective_temporal_mode: str = "none",
        a2v_selective_temporal_heads: dict[int, tuple[int, ...]] | None = None,
        a2v_selective_temporal_window_seconds: float = 0.25,
        a2v_attention_recorder: A2VAttentionRecorder | None = None,
        return_video_latent: bool = False,
    ) -> tuple[Iterator[torch.Tensor] | torch.Tensor, Audio]:
        """
        Args:
            shot_cut_frames:          Frame indices where shots change, e.g. [53, 101, 141].
            audio_timestamps:         Timestamps (seconds) where audio segments change, e.g. [3.5, 9.0].
            use_sparse_self_attention:
                True  → video self-attn block-diagonal + audio self-attn block-diagonal
                False → video self-attn full           + audio self-attn full
            use_video_first_frame_summary_attention:
                True  → override the video setting with HoloCine-style local-shot
                        attention plus every shot's first latent-frame spatial K/V.
            video_first_frame_summary_attention_mode:
                ``bidirectional`` uses all shot summaries; ``causal`` uses only
                current and preceding shot summaries.
            video_first_frame_summary_previous_window_frames:
                Number of latent frames immediately before each shot boundary
                visible to the following shot. Zero keeps summary-only behavior.
            use_sparse_cross_attention:
                True  → video cross-attn per-shot mask + audio cross-attn per-segment mask
                False → video cross-attn full          + audio cross-attn full
            skip_av_cross_attention:
                True  → skip AV cross-attn entirely via perturbation (saves Q/K/V compute).
                        Text cross-attention is always active. This is the default.
                False → AV cross-attn is active. If use_av_mask_cross_attention is also
                        True, a temporal-overlap mask is applied; otherwise full attention.
            enable_shifted_pair_head_mask:
                True  → audio cross-attn uses per-head shifted-pair mask so every
                        adjacent segment boundary is covered by at least one head group.
                False → standard per-segment hard mask (all heads identical).
        """
        assert_resolution(height=height, width=width, is_two_stage=False)
        self.last_a2v_null_route_stats: dict[str, float | int] | None = None
        if visible_speech_a2v_null_kv_route:
            if (
                not math.isfinite(a2v_null_kv_transition_guard_seconds)
                or a2v_null_kv_transition_guard_seconds < 0
            ):
                raise ValueError(
                    "A2V null-K/V transition guard must be finite and non-negative"
                )
            if (
                not math.isfinite(a2v_null_kv_max_route_seconds)
                or a2v_null_kv_max_route_seconds < 0
            ):
                raise ValueError(
                    "A2V null-K/V max route seconds must be finite and non-negative"
                )
            if skip_av_cross_attention:
                raise ValueError("A2V semantic-null K/V routing requires AV cross-attention")
            if not use_video_av_visible_speech_conditioning:
                raise ValueError("A2V semantic-null K/V routing requires visible-speech conditioning")
            if visible_speech_counterfactual_noav_route or visible_speech_dual_audio_latent_route:
                raise ValueError("A2V semantic-null K/V routing cannot be combined with legacy counterfactual routes")
            if visible_speech_temporal_null or a2v_selective_temporal_mode != "none":
                raise ValueError("A2V semantic-null K/V routing cannot be combined with temporal A2V interventions")
            if visible_speech_null_blend_beta > 0 or a2v_dual_suffix_start_block >= 0:
                raise ValueError("A2V semantic-null K/V routing cannot be combined with null blend or dual suffix")
            if a2v_attention_recorder is not None:
                raise ValueError("A2V semantic-null K/V routing does not support attention capture")
            if a2v_null_kv_modality_guidance:
                if math.isclose(video_guider_params.modality_scale, 1.0):
                    raise ValueError("Null-K/V modality guidance requires A2V modality guidance scale != 1")
            elif not math.isclose(video_guider_params.modality_scale, 1.0):
                raise ValueError(
                    "A2V semantic-null K/V routing requires A2V modality guidance scale 1 "
                    "unless null-K/V modality guidance is enabled"
                )
            if a2v_null_kv_three_state_guidance and not a2v_null_kv_modality_guidance:
                raise ValueError(
                    "Three-state modality guidance requires null-K/V modality guidance"
                )
            if audio_guider_params is not None and not math.isclose(audio_guider_params.modality_scale, 1.0):
                raise ValueError("A2V semantic-null K/V routing requires V2A modality guidance scale 1")
            if not all(
                math.isclose(value, 1.0)
                for value in (
                    visible_speech_state1_gain,
                    visible_speech_state0_gain,
                    visible_speech_state1_temperature,
                    visible_speech_state0_temperature,
                )
            ):
                raise ValueError("A2V semantic-null K/V routing requires neutral gains and temperatures")
            if not 0.0 <= visible_speech_counterfactual_route_lambda <= 1.0:
                raise ValueError("A2V semantic-null K/V route lambda must lie in [0, 1]")
            if visible_speech_counterfactual_route_start_step < 0:
                raise ValueError("A2V semantic-null K/V route start step must be non-negative")
            if visible_speech_counterfactual_route_ramp_steps < 0:
                raise ValueError("A2V semantic-null K/V route ramp steps must be non-negative")
            if (
                cross_attn_mask_schedule
                not in {"constant", "early-audio-mask-late-full"}
                or av_cross_attn_mask_schedule != "constant"
                or audio_self_attn_mask_schedule != "constant"
            ):
                raise ValueError(
                    "A2V semantic-null K/V routing supports constant schedules or the "
                    "60s early-audio-mask-late-full text-cross schedule only"
                )

        generator = torch.Generator(device=self.device).manual_seed(seed)
        noiser    = GaussianNoiser(generator=generator)
        stepper   = EulerDiffusionStep()
        dtype     = torch.bfloat16

        # ── 1. Encode positive prompt (segmented, matches training) ───────────
        v_context_p, a_context_p, text_boundaries, text_total_valid = _encode_segmented_prompt(
            prompt=prompt,
            model_ledger=self.model_ledger,
            device=self.device,
            dtype=dtype,
            max_length=text_max_length,
            include_speech=True,
            include_sound=True,
        )
        global_range      = text_boundaries["global"]
        shot_text_ranges  = text_boundaries["shots"]
        audio_text_ranges = text_boundaries["audio"]

        counterfactual_a_context_p = None
        counterfactual_text_boundaries = None
        counterfactual_text_total_valid = None
        if (
            visible_speech_counterfactual_no_speech_audio_prompt
            or visible_speech_a2v_null_kv_route
        ):
            counterfactual_prompt = _build_counterfactual_no_speech_prompt(prompt)
            _, counterfactual_a_context_p, counterfactual_text_boundaries, counterfactual_text_total_valid = (
                _encode_segmented_prompt(
                    prompt=counterfactual_prompt,
                    model_ledger=self.model_ledger,
                    device=self.device,
                    dtype=dtype,
                    max_length=text_max_length,
                    include_speech=True,
                    include_sound=True,
                )
            )
        if visible_speech_dual_audio_latent_route and counterfactual_a_context_p is None:
            raise ValueError(
                "Dual audio-latent routing requires an encoded <NO SPEECH> audio context"
            )

        # ── Encode negative prompt ────────────────────────────────────────────
        ctx_n = encode_prompts(
            [negative_prompt],
            self.model_ledger,
            enhance_first_prompt=False,
        )[0]
        v_context_n, a_context_n = ctx_n.video_encoding, ctx_n.audio_encoding

        # ── 2. Latent-space dimensions ────────────────────────────────────────
        latent_h = height // 32
        latent_w = width  // 32
        latent_t = (num_frames - 1) // 8 + 1
        video_seq_len = latent_t * latent_h * latent_w

        # ── 3. Build attention masks ──────────────────────────────────────────
        video_self_attn_mask: torch.Tensor | None = None
        audio_self_attn_mask: torch.Tensor | None = None
        video_cross_mask:     torch.Tensor | None = None
        audio_cross_mask:     torch.Tensor | None = None
        counterfactual_audio_cross_mask: torch.Tensor | None = None
        av_cross_mask:        torch.Tensor | None = None
        audio_speaker_ids:    torch.Tensor | None = None
        video_visible_role_mask: torch.Tensor | None = None
        video_visible_speech_state_factory: Callable[[torch.Tensor], torch.Tensor] | None = None
        video_a2v_null_route_gate_factory: Callable[[torch.Tensor], torch.Tensor] | None = None

        v_bounds = None
        a_bounds = None
        audio_seq_len = None
        use_video_sparse_self = (
            use_sparse_self_attention
            if use_video_sparse_self_attention is None
            else use_video_sparse_self_attention
        )
        use_audio_sparse_self = (
            use_sparse_self_attention
            if use_audio_sparse_self_attention is None
            else use_audio_sparse_self_attention
        )

        if use_video_av_visible_role_set_conditioning:
            visible_role_records = visible_role_records_from_prompt(
                prompt,
                max_speakers=max_audio_speakers,
            )
            shot_ids = [record["shot_id"] for record in visible_role_records]
            video_visible_role_mask = build_visible_role_mask(
                batch_visible_roles=[visible_role_records],
                batch_shot_ids=[shot_ids],
                batch_shot_cut_frames=[shot_cut_frames or []],
                num_latent_frames=latent_t,
                height=latent_h,
                width=latent_w,
                device=self.device,
                dtype=dtype,
                max_speakers=max_audio_speakers,
            )
            video_visible_role_mask = apply_visible_role_intervention(
                video_visible_role_mask,
                video_visible_role_intervention,
            )
            print(
                "[visible-role] "
                f"records={visible_role_records} "
                f"intervention={video_visible_role_intervention} "
                f"channel_sums={video_visible_role_mask.sum(dim=(0, 1)).tolist()}"
            )

        if use_video_av_visible_speech_conditioning:
            if shot_cut_frames is None:
                raise ValueError("Visible-speech state conditioning requires shot_cut_frames")
            if visible_speech_a2v_null_kv_route and visible_speech_state_intervention != "matched":
                raise ValueError("A2V semantic-null K/V routing requires matched visible-speech state")

            def video_visible_speech_state_factory(video_positions: torch.Tensor) -> torch.Tensor:
                return _build_prompt_visible_speech_state(
                    prompt=visible_speech_state_prompt or prompt,
                    shot_cut_frames=shot_cut_frames,
                    video_positions=video_positions,
                    num_latent_frames=latent_t,
                    height=latent_h,
                    width=latent_w,
                    max_speakers=max_audio_speakers,
                    intervention=visible_speech_state_intervention,
                )

            if visible_speech_a2v_null_kv_route:

                def video_a2v_null_route_gate_factory(video_positions: torch.Tensor) -> torch.Tensor:
                    raw_gate = _build_prompt_offscreen_speech_gate(
                        prompt=visible_speech_state_prompt or prompt,
                        shot_cut_frames=shot_cut_frames,
                        video_positions=video_positions,
                        num_latent_frames=latent_t,
                        height=latent_h,
                        width=latent_w,
                        max_speakers=max_audio_speakers,
                    )
                    limited_gate, route_stats = _limit_offscreen_speech_gate_temporal_dose(
                        raw_gate,
                        video_positions,
                        transition_guard_seconds=a2v_null_kv_transition_guard_seconds,
                        max_route_seconds=a2v_null_kv_max_route_seconds,
                    )
                    self.last_a2v_null_route_stats = route_stats
                    print(
                        "[a2v-null-route-dose] "
                        f"raw={route_stats['raw_route_seconds']:.3f}s "
                        f"guarded={route_stats['guarded_route_seconds']:.3f}s "
                        f"limited={route_stats['limited_route_seconds']:.3f}s "
                        f"fraction={route_stats['limited_route_fraction']:.6f} "
                        f"spans={route_stats['surviving_span_count']}/"
                        f"{route_stats['active_span_count']}"
                    )
                    return limited_gate

        # ── Video masks (require shot_cut_frames) ─────────────────────────────
        if shot_cut_frames is not None:
            v_bounds = video_shot_boundaries(shot_cut_frames, latent_t, latent_h, latent_w)

            if len(v_bounds) > 1 and (
                use_video_sparse_self or use_video_first_frame_summary_attention
            ):
                if use_video_first_frame_summary_attention:
                    v_sa_2d = build_holocine_first_frame_self_attn_mask(
                        boundaries=v_bounds,
                        total_seq_len=video_seq_len,
                        tokens_per_frame=latent_h * latent_w,
                        device=self.device,
                        dtype=dtype,
                        causal=video_first_frame_summary_attention_mode == "causal",
                        previous_window_frames=(
                            video_first_frame_summary_previous_window_frames
                        ),
                    )
                else:
                    v_sa_2d = build_shot_self_attn_mask(
                        v_bounds, video_seq_len, device=self.device, dtype=dtype
                    )
                video_self_attn_mask = v_sa_2d.unsqueeze(0)  # [1, T_video, T_video]

            if use_sparse_cross_attention:
                video_cross_mask = build_cross_attn_mask_from_batch(
                    shot_boundaries=v_bounds,
                    text_global_start=global_range[0],
                    text_global_end=global_range[1],
                    text_shot_ranges=shot_text_ranges,
                    T_query=video_seq_len,
                    T_text=text_max_length,
                    batch_size=1,
                    device=self.device,
                    dtype=dtype,
                    text_total_valid=text_total_valid,
                )

        # ── Audio masks (require audio_timestamps) ────────────────────────────
        if audio_timestamps is not None:
            audio_duration_s = num_frames / frame_rate
            audio_seq_len    = int(math.ceil(audio_duration_s / 0.04))

            a_bounds = audio_shot_boundaries(audio_timestamps, audio_seq_len)

            if len(a_bounds) > 1 and use_audio_sparse_self:
                a_sa_2d = build_shot_self_attn_mask(
                    a_bounds, audio_seq_len, device=self.device, dtype=dtype
                )
                audio_self_attn_mask = a_sa_2d.unsqueeze(0)  # [1, T_audio, T_audio]

            if use_sparse_cross_attention:
                # Build audio cross-attn mask even for single segment (mirror training)
                if enable_shifted_pair_head_mask:
                    audio_cross_mask = build_shifted_pair_cross_attn_mask(
                        shot_boundaries=a_bounds,
                        text_global_start=global_range[0],
                        text_global_end=global_range[1],
                        text_shot_ranges=audio_text_ranges,
                        T_query=audio_seq_len,
                        T_text=text_max_length,
                        batch_size=1,
                        num_heads=shifted_pair_num_heads,
                        shifted_pair_head_ratio=shifted_pair_head_ratio,
                        device=self.device,
                        dtype=dtype,
                        text_total_valid=text_total_valid,
                        keep_current_only_heads=keep_current_only_heads,
                        full_attention_heads=full_attention_heads,
                        full_attention_paired_mask=full_attention_paired_mask,
                        mask_value=cross_attn_mask_value,
                    )
                else:
                    audio_cross_mask = build_cross_attn_mask_from_batch(
                        shot_boundaries=a_bounds,
                        text_global_start=global_range[0],
                        text_global_end=global_range[1],
                        text_shot_ranges=audio_text_ranges,
                        T_query=audio_seq_len,
                        T_text=text_max_length,
                        batch_size=1,
                        device=self.device,
                        dtype=dtype,
                        text_total_valid=text_total_valid,
                        mask_value=cross_attn_mask_value,
                    )

                if counterfactual_a_context_p is not None:
                    if enable_shifted_pair_head_mask:
                        raise ValueError(
                            "<NO SPEECH> counterfactual does not support shifted-pair audio masks"
                        )
                    assert counterfactual_text_boundaries is not None
                    assert counterfactual_text_total_valid is not None
                    quiet_audio_ranges = counterfactual_text_boundaries["audio"]
                    expected_ranges = len(audio_text_ranges)
                    if len(quiet_audio_ranges) != expected_ranges:
                        raise ValueError(
                            "<NO SPEECH> prompt changed audio segment count: "
                            f"expected={expected_ranges} actual={len(quiet_audio_ranges)}"
                        )
                    counterfactual_audio_cross_mask = build_cross_attn_mask_from_batch(
                        shot_boundaries=a_bounds,
                        text_global_start=counterfactual_text_boundaries["global"][0],
                        text_global_end=counterfactual_text_boundaries["global"][1],
                        text_shot_ranges=quiet_audio_ranges,
                        T_query=audio_seq_len,
                        T_text=text_max_length,
                        batch_size=1,
                        device=self.device,
                        dtype=dtype,
                        text_total_valid=counterfactual_text_total_valid,
                        mask_value=cross_attn_mask_value,
                    )

            if use_audio_speaker_conditioning or use_audio_av_speaker_conditioning:
                parsed_for_speakers = parse_prompt(prompt)
                audio_speaker_ids = build_active_speaker_ids_from_segments(
                    [
                        {
                            "kind": seg.kind,
                            "start": seg.start,
                            "end": seg.end,
                            "speaker_or_source": seg.speaker_or_source,
                            "text": seg.text,
                        }
                        for seg in parsed_for_speakers.audio_segments
                    ],
                    audio_seq_len=audio_seq_len,
                    device=self.device,
                    max_speakers=max_audio_speakers,
                ).unsqueeze(0)

        # ── AV cross-attention mask (requires both shot_cut_frames and audio_timestamps) ──
        if (
            not skip_av_cross_attention
            and use_av_mask_cross_attention
            and v_bounds is not None
            and a_bounds is not None
            and audio_seq_len is not None
        ):
            av_cross_mask = build_av_cross_attn_mask(
                video_boundaries=v_bounds,
                audio_boundaries=a_bounds,
                shot_cut_frames=shot_cut_frames,
                audio_timestamps=audio_timestamps,
                fps=frame_rate,
                video_seq_len=video_seq_len,
                audio_seq_len=audio_seq_len,
                batch_size=1,
                device=self.device,
                dtype=dtype,
            )

        # ── 4. Image conditionings ────────────────────────────────────────────
        stage_1_output_shape = VideoPixelShape(
            batch=1, frames=num_frames, width=width, height=height, fps=frame_rate
        )
        video_encoder = self.model_ledger.video_encoder()
        stage_1_conditionings = combined_image_conditionings(
            images=images,
            height=stage_1_output_shape.height,
            width=stage_1_output_shape.width,
            video_encoder=video_encoder,
            dtype=dtype,
            device=self.device,
        )
        torch.cuda.synchronize()
        del video_encoder
        cleanup_memory()

        # ── 5. Denoising ──────────────────────────────────────────────────────
        transformer = self.model_ledger.transformer()
        transformer.a2v_dual_suffix_start_block = (
            a2v_dual_suffix_start_block if a2v_dual_suffix_start_block >= 0 else None
        )
        selective_head_map = a2v_selective_temporal_heads or {}
        if a2v_selective_temporal_mode != "none":
            blocks = getattr(getattr(transformer, "velocity_model", transformer), "transformer_blocks")
            for block_idx, head_ids in selective_head_map.items():
                if block_idx >= len(blocks):
                    raise ValueError(
                        f"Selective temporal block {block_idx} out of range for {len(blocks)} blocks"
                    )
                attention = blocks[block_idx].audio_to_video_attn
                if any(head_id >= attention.heads for head_id in head_ids):
                    raise ValueError(
                        f"Selective temporal heads {head_ids} out of range for block {block_idx}"
                    )
                attention.selective_temporal_mode = a2v_selective_temporal_mode
                attention.selective_temporal_heads = head_ids
                attention.selective_temporal_window_seconds = a2v_selective_temporal_window_seconds
            print(
                "[a2v-selective-temporal] "
                f"mode={a2v_selective_temporal_mode} heads={selective_head_map} "
                f"window={a2v_selective_temporal_window_seconds:.6f}s"
            )
        if a2v_attention_recorder is not None:
            a2v_attention_recorder.attach(transformer)
        sigmas = LTX2Scheduler().execute(steps=num_inference_steps).to(dtype=torch.float32, device=self.device)

        video_guider_factory = create_multimodal_guider_factory(
            params=video_guider_params,
            negative_context=v_context_n,
        )
        audio_guider_factory = create_multimodal_guider_factory(
            params=audio_guider_params,
            negative_context=a_context_n,
        )

        has_sparse = (
            video_self_attn_mask is not None
            or audio_self_attn_mask is not None
            or video_cross_mask   is not None
            or audio_cross_mask   is not None
            or av_cross_mask      is not None
            or audio_speaker_ids  is not None
            or video_visible_role_mask is not None
            or video_visible_speech_state_factory is not None
            or skip_av_cross_attention
            or a2v_attention_recorder is not None
        )

        if has_sparse:
            denoise_fn = _sparse_multi_modal_guider_factory_denoising_func(
                video_guider_factory=video_guider_factory,
                audio_guider_factory=audio_guider_factory,
                v_context=v_context_p,
                a_context=a_context_p,
                transformer=transformer,
                video_self_attn_mask=video_self_attn_mask,
                audio_self_attn_mask=audio_self_attn_mask,
                video_context_mask=video_cross_mask,
                audio_context_mask=audio_cross_mask,
                av_cross_mask=av_cross_mask,
                audio_speaker_ids=audio_speaker_ids,
                video_visible_role_mask=video_visible_role_mask,
                video_visible_speech_state_factory=video_visible_speech_state_factory,
                video_a2v_null_route_gate_factory=video_a2v_null_route_gate_factory,
                visible_speech_state1_gain=visible_speech_state1_gain,
                visible_speech_state0_gain=visible_speech_state0_gain,
                visible_speech_state1_temperature=visible_speech_state1_temperature,
                visible_speech_state0_temperature=visible_speech_state0_temperature,
                visible_speech_null_blend_beta=visible_speech_null_blend_beta,
                visible_speech_counterfactual_noav_route=(
                    visible_speech_counterfactual_noav_route
                    and not visible_speech_dual_audio_latent_route
                ),
                counterfactual_audio_prompt_context=(
                    None
                    if (
                        visible_speech_dual_audio_latent_route
                        or visible_speech_a2v_null_kv_route
                    )
                    else counterfactual_a_context_p
                ),
                counterfactual_audio_context_mask=(
                    None
                    if (
                        visible_speech_dual_audio_latent_route
                        or visible_speech_a2v_null_kv_route
                    )
                    else counterfactual_audio_cross_mask
                ),
                visible_speech_counterfactual_route_start_step=(
                    visible_speech_counterfactual_route_start_step
                ),
                visible_speech_counterfactual_route_ramp_steps=(
                    visible_speech_counterfactual_route_ramp_steps
                ),
                visible_speech_counterfactual_route_lambda=(
                    visible_speech_counterfactual_route_lambda
                ),
                visible_speech_counterfactual_local_delta=(
                    visible_speech_counterfactual_local_delta
                ),
                visible_speech_counterfactual_spatial_prior_power=(
                    visible_speech_counterfactual_spatial_prior_power
                ),
                visible_speech_temporal_null=visible_speech_temporal_null,
                skip_av_cross=skip_av_cross_attention,
                a2v_null_kv_modality_guidance=a2v_null_kv_modality_guidance,
                a2v_null_kv_three_state_guidance=(
                    a2v_null_kv_three_state_guidance
                ),
                a2v_attention_recorder=a2v_attention_recorder,
            )
        else:
            denoise_fn = multi_modal_guider_factory_denoising_func(
                video_guider_factory=video_guider_factory,
                audio_guider_factory=audio_guider_factory,
                v_context=v_context_p,
                a_context=a_context_p,
                transformer=transformer,
            )

        quiet_audio_denoise_fn = None
        if visible_speech_dual_audio_latent_route:
            if not has_sparse:
                raise ValueError("Dual audio-latent routing requires visible-speech state conditioning")
            assert counterfactual_a_context_p is not None
            quiet_audio_denoise_fn = _sparse_multi_modal_guider_factory_denoising_func(
                video_guider_factory=video_guider_factory,
                audio_guider_factory=audio_guider_factory,
                v_context=v_context_p,
                a_context=counterfactual_a_context_p,
                transformer=transformer,
                video_self_attn_mask=video_self_attn_mask,
                audio_self_attn_mask=audio_self_attn_mask,
                video_context_mask=video_cross_mask,
                audio_context_mask=counterfactual_audio_cross_mask,
                av_cross_mask=av_cross_mask,
                audio_speaker_ids=None,
                video_visible_role_mask=video_visible_role_mask,
                video_visible_speech_state_factory=video_visible_speech_state_factory,
                skip_av_cross=False,
                skip_v2a_cross_only=True,
            )
            print(
                "[dual-audio-latent-null] enabled: same initial audio noise, "
                "independent native/<NO SPEECH> audio Euler trajectories; "
                "quiet A2V=on quiet V2A=off final audio=native"
            )

        semantic_null_velocity_model = None
        semantic_null_transformer = None
        if visible_speech_a2v_null_kv_route:
            if not has_sparse:
                raise ValueError("A2V semantic-null K/V routing requires visible-speech state conditioning")
            if counterfactual_a_context_p is None:
                raise RuntimeError("A2V semantic-null K/V routing is missing <NO SPEECH> context")
            semantic_null_velocity_model = transformer.velocity_model
            semantic_null_transformer = transformer
            if a2v_null_kv_modality_guidance:
                print(
                    "[a2v-semantic-null-kv] enabled: null K/V is scoped only to the "
                    "video modality-negative pass; positive/text-negative/STG remain native"
                )
            else:
                print(
                    "[a2v-semantic-null-kv] enabled: one shared-weight audio-only null pass per step; "
                    "projected null K/V cached per block; final audio=native"
                )
        use_late_full_video_cross = cross_attn_mask_schedule == "early-mask-late-full"
        use_late_full_audio_cross = cross_attn_mask_schedule in {
            "early-mask-late-full",
            "early-audio-mask-late-full",
        }
        use_late_full_av_cross = av_cross_attn_mask_schedule == "early-mask-late-full"
        use_late_full_audio_self = audio_self_attn_mask_schedule == "early-sparse-late-full"
        if (
            use_late_full_audio_cross
            and use_late_full_audio_self
            and abs(cross_attn_mask_switch_ratio - audio_self_attn_mask_switch_ratio) > 1e-6
        ):
            raise ValueError(
                "cross_attn_mask_switch_ratio and audio_self_attn_mask_switch_ratio must match "
                "when both schedules are enabled in the current two-phase denoising loop."
            )
        late_full_denoise_fn = None
        if (
            use_late_full_audio_cross
            or use_late_full_video_cross
            or use_late_full_audio_self
            or use_late_full_av_cross
        ):
            late_full_denoise_fn = _sparse_multi_modal_guider_factory_denoising_func(
                video_guider_factory=video_guider_factory,
                audio_guider_factory=audio_guider_factory,
                v_context=v_context_p,
                a_context=a_context_p,
                transformer=transformer,
                video_self_attn_mask=video_self_attn_mask,
                audio_self_attn_mask=None if use_late_full_audio_self else audio_self_attn_mask,
                video_context_mask=None if use_late_full_video_cross else video_cross_mask,
                audio_context_mask=None if use_late_full_audio_cross else audio_cross_mask,
                av_cross_mask=None if use_late_full_av_cross else av_cross_mask,
                audio_speaker_ids=audio_speaker_ids,
                video_visible_role_mask=video_visible_role_mask,
                video_visible_speech_state_factory=video_visible_speech_state_factory,
                video_a2v_null_route_gate_factory=video_a2v_null_route_gate_factory,
                visible_speech_state1_gain=visible_speech_state1_gain,
                visible_speech_state0_gain=visible_speech_state0_gain,
                visible_speech_state1_temperature=visible_speech_state1_temperature,
                visible_speech_state0_temperature=visible_speech_state0_temperature,
                visible_speech_null_blend_beta=visible_speech_null_blend_beta,
                visible_speech_counterfactual_noav_route=(
                    visible_speech_counterfactual_noav_route
                    and not visible_speech_dual_audio_latent_route
                ),
                counterfactual_audio_prompt_context=(
                    None
                    if (
                        visible_speech_dual_audio_latent_route
                        or visible_speech_a2v_null_kv_route
                    )
                    else counterfactual_a_context_p
                ),
                counterfactual_audio_context_mask=(
                    None
                    if (
                        visible_speech_dual_audio_latent_route
                        or visible_speech_a2v_null_kv_route
                        or use_late_full_audio_cross
                    )
                    else counterfactual_audio_cross_mask
                ),
                visible_speech_counterfactual_route_start_step=(
                    visible_speech_counterfactual_route_start_step
                ),
                visible_speech_counterfactual_route_ramp_steps=(
                    visible_speech_counterfactual_route_ramp_steps
                ),
                visible_speech_counterfactual_route_lambda=(
                    visible_speech_counterfactual_route_lambda
                ),
                visible_speech_counterfactual_local_delta=(
                    visible_speech_counterfactual_local_delta
                ),
                visible_speech_counterfactual_spatial_prior_power=(
                    visible_speech_counterfactual_spatial_prior_power
                ),
                visible_speech_temporal_null=visible_speech_temporal_null,
                skip_av_cross=skip_av_cross_attention,
                a2v_null_kv_modality_guidance=a2v_null_kv_modality_guidance,
                a2v_null_kv_three_state_guidance=(
                    a2v_null_kv_three_state_guidance
                ),
                a2v_attention_recorder=a2v_attention_recorder,
            )

        def first_stage_denoising_loop(
            sigmas: torch.Tensor,
            video_state: LatentState,
            audio_state: LatentState,
            stepper: DiffusionStepProtocol,
        ) -> tuple[LatentState, LatentState]:
            if semantic_null_velocity_model is not None:
                num_steps = len(sigmas) - 1
                schedule_switch_ratio = (
                    cross_attn_mask_switch_ratio
                    if use_late_full_audio_cross or use_late_full_video_cross
                    else (
                        audio_self_attn_mask_switch_ratio
                        if use_late_full_audio_self
                        else av_cross_attn_mask_switch_ratio
                    )
                )
                schedule_switch_step = max(
                    0, min(num_steps, int(round(num_steps * schedule_switch_ratio)))
                )
                quiet_audio_state = dataclass_replace(
                    audio_state,
                    latent=audio_state.latent.clone(),
                )
                if quiet_audio_state.latent.data_ptr() == audio_state.latent.data_ptr():
                    raise RuntimeError("Native and semantic-null audio latent storage unexpectedly aliases")
                diagnostic_steps = {0, max(0, (len(sigmas) - 2) // 2), len(sigmas) - 2}
                for step_idx, sigma in enumerate(tqdm(sigmas[:-1])):
                    use_late_schedule = (
                        late_full_denoise_fn is not None
                        and step_idx >= schedule_switch_step
                    )
                    video_reference = modality_from_latent_state(
                        video_state,
                        v_context_p,
                        sigma,
                    )
                    quiet_audio_modality = modality_from_latent_state(
                        quiet_audio_state,
                        counterfactual_a_context_p,
                        sigma,
                    )
                    quiet_audio_modality = dataclass_replace(
                        quiet_audio_modality,
                        context_mask=(
                            None
                            if use_late_schedule and use_late_full_audio_cross
                            else counterfactual_audio_cross_mask
                        ),
                        attention_mask=audio_self_attn_mask,
                        av_cross_mask=av_cross_mask,
                        speaker_ids=None,
                    )
                    route_strength = _counterfactual_route_weight(
                        step_idx,
                        start_step=visible_speech_counterfactual_route_start_step,
                        ramp_steps=visible_speech_counterfactual_route_ramp_steps,
                        maximum=visible_speech_counterfactual_route_lambda,
                    )
                    cache_bytes = 0
                    semantic_null_velocity_model.begin_a2v_null_kv_capture(video_reference)
                    try:
                        _, quiet_audio = semantic_null_transformer(
                            video=None,
                            audio=quiet_audio_modality,
                            perturbations=None,
                        )
                        if quiet_audio is None:
                            raise RuntimeError("Audio-only semantic-null pass returned no audio prediction")
                        semantic_null_velocity_model.finish_a2v_null_kv_capture()
                        cache_bytes = semantic_null_velocity_model.a2v_null_kv_cache_bytes()
                        if route_strength > 0 and not a2v_null_kv_modality_guidance:
                            semantic_null_velocity_model.activate_a2v_null_kv_routing(route_strength)
                        active_denoise_fn = (
                            late_full_denoise_fn
                            if use_late_schedule
                            else denoise_fn
                        )
                        native_video, native_audio = active_denoise_fn(
                            video_state,
                            audio_state,
                            sigmas,
                            step_idx,
                        )
                    finally:
                        semantic_null_velocity_model.clear_a2v_null_kv_cache()

                    native_video = post_process_latent(
                        native_video,
                        video_state.denoise_mask,
                        video_state.clean_latent,
                    )
                    native_audio = post_process_latent(
                        native_audio,
                        audio_state.denoise_mask,
                        audio_state.clean_latent,
                    )
                    quiet_audio = post_process_latent(
                        quiet_audio,
                        quiet_audio_state.denoise_mask,
                        quiet_audio_state.clean_latent,
                    )
                    video_state = dataclass_replace(
                        video_state,
                        latent=stepper.step(video_state.latent, native_video, sigmas, step_idx),
                    )
                    audio_state = dataclass_replace(
                        audio_state,
                        latent=stepper.step(audio_state.latent, native_audio, sigmas, step_idx),
                    )
                    quiet_audio_state = dataclass_replace(
                        quiet_audio_state,
                        latent=stepper.step(
                            quiet_audio_state.latent,
                            quiet_audio,
                            sigmas,
                            step_idx,
                        ),
                    )
                    if step_idx in diagnostic_steps:
                        latent_delta = (
                            audio_state.latent.float() - quiet_audio_state.latent.float()
                        ).abs()
                        print(
                            "[a2v-semantic-null-kv-step] "
                            f"step={step_idx} route_strength={route_strength:.6f} "
                            f"attention_phase={'late-full' if use_late_schedule else 'early'} "
                            f"cache_mib={cache_bytes / (1024 ** 2):.2f} "
                            f"audio_latent_mean_abs_delta={latent_delta.mean().item():.8f} "
                            f"audio_latent_max_abs_delta={latent_delta.max().item():.8f}"
                        )
                return video_state, audio_state
            if quiet_audio_denoise_fn is not None:
                if late_full_denoise_fn is not None:
                    raise ValueError(
                        "Dual audio-latent routing does not support scheduled mask switching"
                    )
                if video_visible_speech_state_factory is None:
                    raise RuntimeError("Dual audio-latent routing requires visible-speech state")
                quiet_audio_state = dataclass_replace(
                    audio_state,
                    latent=audio_state.latent.clone(),
                )
                if quiet_audio_state.latent.data_ptr() == audio_state.latent.data_ptr():
                    raise RuntimeError("Native and quiet audio latent storage unexpectedly aliases")
                state = video_visible_speech_state_factory(video_state.positions).to(
                    device=video_state.latent.device,
                    dtype=video_state.latent.dtype,
                ).unsqueeze(-1)
                state = state.expand(video_state.latent.shape[0], -1, -1)
                quiet_mask = 1.0 - state
                diagnostic_steps = {0, max(0, (len(sigmas) - 2) // 2), len(sigmas) - 2}
                for step_idx, _ in enumerate(tqdm(sigmas[:-1])):
                    native_video, native_audio = denoise_fn(
                        video_state, audio_state, sigmas, step_idx
                    )
                    quiet_video, quiet_audio = quiet_audio_denoise_fn(
                        video_state, quiet_audio_state, sigmas, step_idx
                    )
                    route_weight = _counterfactual_route_weight(
                        step_idx,
                        start_step=visible_speech_counterfactual_route_start_step,
                        ramp_steps=visible_speech_counterfactual_route_ramp_steps,
                        maximum=visible_speech_counterfactual_route_lambda,
                    )
                    routed_video = native_video + route_weight * quiet_mask * (
                        quiet_video - native_video
                    )
                    routed_video = post_process_latent(
                        routed_video, video_state.denoise_mask, video_state.clean_latent
                    )
                    native_audio = post_process_latent(
                        native_audio, audio_state.denoise_mask, audio_state.clean_latent
                    )
                    quiet_audio = post_process_latent(
                        quiet_audio,
                        quiet_audio_state.denoise_mask,
                        quiet_audio_state.clean_latent,
                    )
                    video_state = dataclass_replace(
                        video_state,
                        latent=stepper.step(video_state.latent, routed_video, sigmas, step_idx),
                    )
                    audio_state = dataclass_replace(
                        audio_state,
                        latent=stepper.step(audio_state.latent, native_audio, sigmas, step_idx),
                    )
                    quiet_audio_state = dataclass_replace(
                        quiet_audio_state,
                        latent=stepper.step(
                            quiet_audio_state.latent, quiet_audio, sigmas, step_idx
                        ),
                    )
                    if step_idx in diagnostic_steps:
                        latent_delta = (
                            audio_state.latent.float() - quiet_audio_state.latent.float()
                        ).abs()
                        print(
                            "[dual-audio-latent-null-step] "
                            f"step={step_idx} route_weight={route_weight:.6f} "
                            f"audio_latent_mean_abs_delta={latent_delta.mean().item():.8f} "
                            f"audio_latent_max_abs_delta={latent_delta.max().item():.8f}"
                        )
                return video_state, audio_state
            if late_full_denoise_fn is not None:
                return _scheduled_euler_denoising_loop(
                    sigmas=sigmas,
                    video_state=video_state,
                    audio_state=audio_state,
                    stepper=stepper,
                    early_denoise_fn=denoise_fn,
                    late_denoise_fn=late_full_denoise_fn,
                    switch_ratio=(
                        cross_attn_mask_switch_ratio
                        if use_late_full_audio_cross or use_late_full_video_cross
                        else (
                            audio_self_attn_mask_switch_ratio
                            if use_late_full_audio_self
                            else av_cross_attn_mask_switch_ratio
                        )
                    ),
                )
            return euler_denoising_loop(
                sigmas=sigmas,
                video_state=video_state,
                audio_state=audio_state,
                stepper=stepper,
                denoise_fn=denoise_fn,
            )

        video_state, audio_state = denoise_audio_video(
            output_shape=stage_1_output_shape,
            conditionings=stage_1_conditionings,
            noiser=noiser,
            sigmas=sigmas,
            stepper=stepper,
            denoising_loop_fn=first_stage_denoising_loop,
            components=self.pipeline_components,
            dtype=dtype,
            device=self.device,
        )

        if a2v_attention_recorder is not None:
            a2v_attention_recorder.detach()
            capture_npz, capture_metadata = a2v_attention_recorder.save()
            print(f"[a2v-attention] saved reduced capture -> {capture_npz}")
            print(f"[a2v-attention] saved metadata -> {capture_metadata}")

        torch.cuda.synchronize()
        del transformer
        cleanup_memory()

        if return_video_latent:
            decoded_audio = vae_decode_audio(
                audio_state.latent,
                self.model_ledger.audio_decoder(),
                self.model_ledger.vocoder(),
            )
            return video_state.latent.detach().cpu().contiguous(), decoded_audio

        decoded_video = vae_decode_video(
            video_state.latent, self.model_ledger.video_decoder(), generator=generator
        )
        decoded_audio = vae_decode_audio(
            audio_state.latent, self.model_ledger.audio_decoder(), self.model_ledger.vocoder()
        )
        return decoded_video, decoded_audio


# ─────────────────────────────────────────────────────────────────────────────
#  CLI entry-point
# ─────────────────────────────────────────────────────────────────────────────

@torch.inference_mode()
def main() -> None:
    logging.getLogger().setLevel(logging.INFO)
    checkpoint_path = detect_checkpoint_path()
    params          = detect_params(checkpoint_path)
    parser          = default_1_stage_arg_parser(params=params)

    parser.add_argument("--gpu-id",   type=int, default=0, help="GPU index (0-indexed)")
    parser.add_argument("--num-gpus", type=int, default=1, help="Total number of GPUs")
    parser.add_argument("--start-index", type=int, default=0, help="First CSV row to evaluate")
    parser.add_argument("--limit", type=int, default=None, help="Maximum CSV rows to evaluate")
    parser.add_argument(
        "--save-latents-only",
        action="store_true",
        help="Save the post-denoising video latent and decoded audio without loading the video VAE",
    )
    parser.add_argument(
        "--latent-output-path",
        type=str,
        default=None,
        help="Root for latents/audio/manifests written by --save-latents-only",
    )
    parser.add_argument(
        "--no-sparse-self-attention",
        action="store_true",
        help="Disable sparse self-attention for both video and audio (use full attention)",
    )
    parser.add_argument(
        "--no-video-sparse-self-attention",
        action="store_true",
        help="Disable sparse self-attention for video only. Audio follows --no-sparse-self-attention.",
    )
    parser.add_argument(
        "--video-first-frame-summary-attention",
        action="store_true",
        help="Use HoloCine-style video self-attention: each shot sees its full local tokens "
             "plus every shot's first latent-frame spatial tokens.",
    )
    parser.add_argument(
        "--video-first-frame-summary-attention-mode",
        choices=("bidirectional", "causal"),
        default="bidirectional",
        help="Direction of the first-frame summary bank (default: bidirectional).",
    )
    parser.add_argument(
        "--video-first-frame-summary-previous-window-frames",
        type=int,
        default=0,
        help=(
            "Keep this many latent frames immediately before each shot boundary "
            "visible to the following shot (default: 0)."
        ),
    )
    parser.add_argument(
        "--no-audio-sparse-self-attention",
        action="store_true",
        help="Disable sparse self-attention for audio only. Video follows --no-sparse-self-attention.",
    )
    parser.add_argument(
        "--no-sparse-cross-attention",
        action="store_true",
        help="Disable sparse cross-attention for both video and audio (use full attention)",
    )
    parser.add_argument(
        "--no-av-mask-cross-attention",
        action="store_true",
        help="Disable temporal-overlap mask for audio-video cross-attention (use full attention)",
    )
    parser.add_argument(
        "--no-skip-av-cross-attention",
        action="store_true",
        help="Do NOT skip AV cross-attention computation (default: skip via perturbation to save compute). "
             "When AV cross-attn is not skipped, use_av_mask_cross_attention controls masking.",
    )
    parser.add_argument(
        "--enable-shifted-pair-head-mask",
        action="store_true",
        help="Enable per-head shifted-pair mask for audio text cross-attention "
             "(mitigates tail-swallowing at segment boundaries)",
    )
    parser.add_argument(
        "--shifted-pair-head-ratio",
        type=float,
        default=0.5,
        help="Ratio of even-pair vs shifted-pair heads (default 0.5 = 50/50 split)",
    )
    parser.add_argument(
        "--keep-current-only-heads",
        action="store_true",
        help="Split heads into 3 groups: current-only (50%%), even-pair (25%%), shifted-pair (25%%)",
    )
    parser.add_argument(
        "--full-attention-heads",
        action="store_true",
        help="Split heads into 3 groups: full-attention (50%%), even-pair (25%%), shifted-pair (25%%)",
    )
    parser.add_argument(
        "--full-attention-paired-mask",
        action="store_true",
        help="When --full-attention-heads is set, use paired mask for non-full heads instead of single hard mask",
    )
    parser.add_argument(
        "--shifted-pair-num-heads",
        type=int,
        default=32,
        help="Number of audio cross-attention heads (must match model, default 32)",
    )
    parser.add_argument(
        "--cross-attn-mask-value",
        type=float,
        default=-1e4,
        help="Additive bias for blocked cross-attn positions. -1e4 = hard block, -3 to -5 = soft mask (default: -1e4)",
    )
    parser.add_argument(
        "--cross-attn-mask-schedule",
        choices=("constant", "early-mask-late-full", "early-audio-mask-late-full"),
        default="constant",
        help="Denoising-time text cross-attn mask schedule. "
             "constant keeps the same mask for all steps; early-mask-late-full makes both video/audio text "
             "attention full late; early-audio-mask-late-full only makes audio text attention full late.",
    )
    parser.add_argument(
        "--cross-attn-mask-switch-ratio",
        type=float,
        default=0.5,
        help="Fraction of denoising steps using the early masked phase when --cross-attn-mask-schedule=early-mask-late-full.",
    )
    parser.add_argument(
        "--av-cross-attn-mask-schedule",
        choices=("constant", "early-mask-late-full"),
        default="constant",
        help="Denoising-time AV cross-attn mask schedule. "
             "constant keeps the temporal AV mask for all steps; early-mask-late-full uses masked AV early, then full AV.",
    )
    parser.add_argument(
        "--av-cross-attn-mask-switch-ratio",
        type=float,
        default=0.5,
        help="Fraction of denoising steps using the early masked AV phase when "
             "--av-cross-attn-mask-schedule=early-mask-late-full.",
    )
    parser.add_argument(
        "--audio-self-attn-mask-schedule",
        choices=("constant", "early-sparse-late-full"),
        default="constant",
        help="Denoising-time audio self-attn mask schedule. "
             "constant keeps the same sparse/full choice for all steps; "
             "early-sparse-late-full uses segment-sparse audio self-attn early, then full audio self-attn late.",
    )
    parser.add_argument(
        "--audio-self-attn-mask-switch-ratio",
        type=float,
        default=0.5,
        help="Fraction of denoising steps using the early sparse-self phase when "
             "--audio-self-attn-mask-schedule=early-sparse-late-full.",
    )
    parser.add_argument(
        "--use-audio-speaker-conditioning",
        action="store_true",
        help="Add per-audio-token active speaker ids (none/character1/...) to the audio latent path.",
    )
    parser.add_argument(
        "--use-audio-av-speaker-conditioning",
        action="store_true",
        help="Add active speaker ids to audio K/V for video-query cross-attention.",
    )
    parser.add_argument(
        "--max-audio-speakers",
        type=int,
        default=8,
        help="Maximum character id used by --use-audio-speaker-conditioning (default: 8).",
    )
    parser.add_argument(
        "--use-video-av-visible-role-set-conditioning",
        action="store_true",
        help="Add the per-shot visible-character multi-hot set to video Q for A2V cross-attention.",
    )
    parser.add_argument(
        "--video-visible-role-intervention",
        choices=("normal", "zero", "cyclic_swap"),
        default="normal",
        help="Causal intervention on video role channels; audio speaker ids remain unchanged.",
    )
    parser.add_argument(
        "--use-video-av-visible-speech-conditioning",
        action="store_true",
        help="Condition A2V video queries on the strict prompt-derived visible-speech state.",
    )
    parser.add_argument(
        "--visible-speech-state-intervention",
        choices=("matched", "all_quiet", "all_speech"),
        default="matched",
        help="Use the matched state or force a constant state for counterfactual evaluation.",
    )

    parser.add_argument(
        "--visible-speech-state1-gain",
        type=float,
        default=1.0,
        help="Post-A2V residual gain when visible-speech state is 1 (default: 1.0).",
    )
    parser.add_argument(
        "--visible-speech-state0-gain",
        type=float,
        default=1.0,
        help="Post-A2V residual gain when visible-speech state is 0 (default: 1.0).",
    )
    parser.add_argument(
        "--allow-negative-visible-speech-gain",
        action="store_true",
        help="Explicitly allow negative state gains for counterfactual residual-sign experiments.",
    )

    parser.add_argument(
        "--visible-speech-state1-temperature",
        type=float,
        default=1.0,
        help="A2V softmax temperature for state 1; 1.0 preserves pretrained logits.",
    )
    parser.add_argument(
        "--visible-speech-state0-temperature",
        type=float,
        default=1.0,
        help="A2V softmax temperature for state 0; values above 1 flatten attention.",
    )

    parser.add_argument(
        "--a2v-dual-suffix-start-block",
        type=int,
        default=-1,
        help="Inference-only native/control suffix split block; negative disables the dual suffix.",
    )

    parser.add_argument(
        "--visible-speech-null-blend-beta",
        type=float,
        default=0.0,
        help=(
            "Inference-only final-prediction blend from native A2V CFG toward its skip-A2V null "
            "prediction on state-zero video tokens. 0 disables; 1 reaches null; values above 1 extrapolate."
        ),
    )
    parser.add_argument(
        "--visible-speech-counterfactual-noav-route",
        action="store_true",
        help=(
            "Zero-shot route the final CFG/STG video prediction: native AV for state1 "
            "and structurally skipped A2V/V2A for state0. Audio always uses native AV."
        ),
    )
    parser.add_argument(
        "--visible-speech-counterfactual-no-speech-audio-prompt",
        action="store_true",
        help=(
            "Use an all-<NO SPEECH> positive audio-text context for the state0 "
            "counterfactual while keeping A2V/V2A enabled and final audio native."
        ),
    )
    parser.add_argument(
        "--visible-speech-dual-audio-latent-route",
        action="store_true",
        help=(
            "Independently evolve a second <NO SPEECH> audio latent from the same "
            "initial noise and route its AV-conditioned video prediction to state0."
        ),
    )
    parser.add_argument(
        "--visible-speech-a2v-null-kv-route",
        action="store_true",
        help=(
            "Evolve one audio-only <NO SPEECH> trajectory, cache its projected A2V K/V "
            "per block, and route state-zero video queries to that semantic null. "
            "The loaded transformer weights are shared."
        ),
    )
    parser.add_argument(
        "--a2v-null-kv-transition-guard-seconds",
        type=float,
        default=0.0,
        help=(
            "Keep this many seconds at both ends of every off-screen span on native K/V."
        ),
    )
    parser.add_argument(
        "--a2v-null-kv-max-route-seconds",
        type=float,
        default=0.0,
        help=(
            "Maximum effective null-K/V seconds per clip after boundary guarding; "
            "0 disables the global cap. Surviving spans share the budget proportionally."
        ),
    )
    parser.add_argument(
        "--a2v-null-kv-modality-guidance",
        action="store_true",
        help=(
            "Replace only the video modality-negative skip-A2V pass with full-route "
            "semantic-null A2V K/V; positive, text-negative, and STG passes stay native."
        ),
    )
    parser.add_argument(
        "--a2v-null-kv-three-state-guidance",
        action="store_true",
        help=(
            "Apply video modality guidance per token: configured A2V scale for visible "
            "speech, scale 0 for offscreen speech, and scale 1 for silence."
        ),
    )
    parser.add_argument(
        "--visible-speech-counterfactual-route-start-step",
        type=int,
        default=0,
        help="First zero-based denoising step where counterfactual routing may act.",
    )
    parser.add_argument(
        "--visible-speech-counterfactual-route-ramp-steps",
        type=int,
        default=0,
        help="Smoothstep ramp length from zero to the route lambda.",
    )
    parser.add_argument(
        "--visible-speech-counterfactual-route-lambda",
        type=float,
        default=1.0,
        help="Maximum counterfactual subtraction/blend strength.",
    )
    parser.add_argument(
        "--visible-speech-counterfactual-local-delta",
        action="store_true",
        help=(
            "Keep native prediction as the backbone and subtract only the per-time, "
            "spatially centered AV causal delta under the online A2V attention prior."
        ),
    )
    parser.add_argument(
        "--visible-speech-counterfactual-spatial-prior-power",
        type=float,
        default=1.0,
        help="Positive exponent applied to the online A2V spatial-contrast prior.",
    )

    parser.add_argument(
        "--visible-speech-temporal-null",
        action="store_true",
        help="Use native A2V for state1 and W_o(mean_t(to_v(audio))) for state0.",
    )

    parser.add_argument(
        "--a2v-selective-temporal-mode",
        choices=("none", "zero", "null"),
        default="none",
        help="State0 intervention on only the timestamp-local value mass of selected A2V heads.",
    )
    parser.add_argument(
        "--a2v-selective-temporal-heads",
        default="",
        help="Frozen head map formatted as block:h,h;block:h,h.",
    )
    parser.add_argument(
        "--a2v-selective-temporal-window-seconds",
        type=float,
        default=0.25,
        help="Fallback half-width when raw video time bounds are unavailable.",
    )

    parser.add_argument(
        "--a2v-attention-capture-dir",
        default=None,
        help="Optional root directory for reduced, inference-only A2V attention captures.",
    )
    parser.add_argument(
        "--a2v-attention-capture-blocks",
        default="24,32,40,47",
        help="Comma-separated transformer block indices to capture.",
    )
    parser.add_argument(
        "--a2v-attention-capture-steps",
        default="20,25,29",
        help="Comma-separated zero-based denoising step indices to capture.",
    )
    parser.add_argument(
        "--a2v-attention-window-seconds",
        type=float,
        default=0.20,
        help="Half-width in seconds for aligned audio-key attention mass.",
    )
    parser.add_argument(
        "--a2v-attention-query-chunk-size",
        type=int,
        default=256,
        help="Video-query chunk size used when recomputing reduced A2V weights.",
    )
    args = parser.parse_args()
    if args.save_latents_only and not args.latent_output_path:
        parser.error("--save-latents-only requires --latent-output-path")
    if (
        args.video_visible_role_intervention != "normal"
        and not args.use_video_av_visible_role_set_conditioning
    ):
        parser.error(
            "--video-visible-role-intervention requires "
            "--use-video-av-visible-role-set-conditioning"
        )

    if (
        args.visible_speech_state_intervention != "matched"
        and not args.use_video_av_visible_speech_conditioning
    ):
        parser.error(
            "--visible-speech-state-intervention requires "
            "--use-video-av-visible-speech-conditioning"
        )
    gains = (args.visible_speech_state1_gain, args.visible_speech_state0_gain)
    if any(not math.isfinite(gain) for gain in gains):
        parser.error("--visible-speech-state{0,1}-gain must be finite")
    if any(gain < 0 for gain in gains) and not args.allow_negative_visible_speech_gain:
        parser.error(
            "Negative visible-speech gains require --allow-negative-visible-speech-gain"
        )
    if (
        not all(math.isclose(gain, 1.0) for gain in gains)
        and not args.use_video_av_visible_speech_conditioning
    ):
        parser.error(
            "Non-neutral visible-speech gains require --use-video-av-visible-speech-conditioning"
        )
    temperatures = (
        args.visible_speech_state1_temperature,
        args.visible_speech_state0_temperature,
    )
    if any(not math.isfinite(value) or value <= 0 for value in temperatures):
        parser.error("--visible-speech-state{0,1}-temperature must be finite and positive")
    if (
        not all(math.isclose(value, 1.0) for value in temperatures)
        and not args.use_video_av_visible_speech_conditioning
    ):
        parser.error(
            "Non-neutral visible-speech temperatures require --use-video-av-visible-speech-conditioning"
        )
    if not math.isfinite(args.visible_speech_null_blend_beta) or args.visible_speech_null_blend_beta < 0:
        parser.error("--visible-speech-null-blend-beta must be finite and non-negative")
    if args.visible_speech_null_blend_beta > 0:
        if not args.use_video_av_visible_speech_conditioning:
            parser.error(
                "--visible-speech-null-blend-beta requires --use-video-av-visible-speech-conditioning"
            )
        if math.isclose(args.a2v_guidance_scale, 1.0):
            parser.error(
                "--visible-speech-null-blend-beta requires --a2v-guidance-scale != 1 "
                "so the skip-A2V prediction is computed"
            )
    if (
        args.visible_speech_counterfactual_no_speech_audio_prompt
        and not args.visible_speech_counterfactual_noav_route
        and not args.visible_speech_a2v_null_kv_route
    ):
        parser.error("<NO SPEECH> audio counterfactual requires counterfactual routing")
    if args.visible_speech_a2v_null_kv_route:
        if (
            not math.isfinite(args.a2v_null_kv_transition_guard_seconds)
            or args.a2v_null_kv_transition_guard_seconds < 0
        ):
            parser.error(
                "--a2v-null-kv-transition-guard-seconds must be finite and non-negative"
            )
        if (
            not math.isfinite(args.a2v_null_kv_max_route_seconds)
            or args.a2v_null_kv_max_route_seconds < 0
        ):
            parser.error(
                "--a2v-null-kv-max-route-seconds must be finite and non-negative"
            )
        if not args.use_video_av_visible_speech_conditioning:
            parser.error("A2V semantic-null K/V routing requires visible-speech conditioning")
        if not args.no_skip_av_cross_attention:
            parser.error("A2V semantic-null K/V routing requires --no-skip-av-cross-attention")
        if args.visible_speech_counterfactual_noav_route or args.visible_speech_dual_audio_latent_route:
            parser.error("A2V semantic-null K/V routing cannot be combined with legacy counterfactual routes")
        if args.visible_speech_temporal_null or args.a2v_selective_temporal_mode != "none":
            parser.error("A2V semantic-null K/V routing cannot be combined with temporal A2V interventions")
        if args.visible_speech_null_blend_beta > 0 or args.a2v_dual_suffix_start_block >= 0:
            parser.error("A2V semantic-null K/V routing cannot be combined with null blend or dual suffix")
        if args.a2v_attention_capture_dir:
            parser.error("A2V semantic-null K/V routing does not support attention capture")
        if args.a2v_null_kv_modality_guidance:
            if math.isclose(args.a2v_guidance_scale, 1.0):
                parser.error("Null-K/V modality guidance requires --a2v-guidance-scale != 1")
        elif not math.isclose(args.a2v_guidance_scale, 1.0):
            parser.error("A2V semantic-null K/V routing requires --a2v-guidance-scale 1")
        if not math.isclose(args.v2a_guidance_scale, 1.0):
            parser.error("A2V semantic-null K/V routing requires --v2a-guidance-scale 1")
        if not all(math.isclose(value, 1.0) for value in (*gains, *temperatures)):
            parser.error("A2V semantic-null K/V routing requires neutral A2V gains and temperatures")
        if not 0.0 <= args.visible_speech_counterfactual_route_lambda <= 1.0:
            parser.error("A2V semantic-null K/V route lambda must lie in [0, 1]")
        if args.visible_speech_counterfactual_route_start_step < 0:
            parser.error("A2V semantic-null K/V route start step must be non-negative")
        if args.visible_speech_counterfactual_route_start_step >= args.num_inference_steps:
            parser.error("A2V semantic-null K/V route start step must be smaller than inference steps")
        if args.visible_speech_counterfactual_route_ramp_steps < 0:
            parser.error("A2V semantic-null K/V route ramp steps must be non-negative")
        if (
            args.cross_attn_mask_schedule
            not in {"constant", "early-audio-mask-late-full"}
            or args.av_cross_attn_mask_schedule != "constant"
            or args.audio_self_attn_mask_schedule != "constant"
        ):
            parser.error(
                "A2V semantic-null K/V routing supports constant schedules or the "
                "60s early-audio-mask-late-full text-cross schedule only"
            )
    if args.visible_speech_dual_audio_latent_route:
        if not args.visible_speech_counterfactual_noav_route:
            parser.error("Dual audio-latent routing requires counterfactual routing")
        if not args.visible_speech_counterfactual_no_speech_audio_prompt:
            parser.error("Dual audio-latent routing requires the <NO SPEECH> audio context")
        if args.visible_speech_counterfactual_local_delta:
            parser.error("Dual audio-latent routing currently supports full-prediction routing only")
        if args.a2v_attention_capture_dir:
            parser.error("Dual audio-latent routing does not support attention capture")
        if (
            args.cross_attn_mask_schedule != "constant"
            or args.av_cross_attn_mask_schedule != "constant"
            or args.audio_self_attn_mask_schedule != "constant"
        ):
            parser.error("Dual audio-latent routing requires constant attention-mask schedules")
    if args.visible_speech_counterfactual_noav_route:
        if not args.use_video_av_visible_speech_conditioning:
            parser.error(
                "--visible-speech-counterfactual-noav-route requires "
                "--use-video-av-visible-speech-conditioning"
            )
        if not args.no_skip_av_cross_attention:
            parser.error(
                "--visible-speech-counterfactual-noav-route requires "
                "--no-skip-av-cross-attention"
            )
        if args.visible_speech_null_blend_beta > 0:
            parser.error(
                "--visible-speech-counterfactual-noav-route cannot be combined with "
                "--visible-speech-null-blend-beta"
            )
        if not math.isclose(args.a2v_guidance_scale, 1.0):
            parser.error(
                "--visible-speech-counterfactual-noav-route requires "
                "--a2v-guidance-scale 1"
            )
        if not math.isclose(args.v2a_guidance_scale, 1.0):
            parser.error(
                "--visible-speech-counterfactual-noav-route requires "
                "--v2a-guidance-scale 1"
            )
        if args.visible_speech_counterfactual_route_start_step < 0:
            parser.error("--visible-speech-counterfactual-route-start-step must be non-negative")
        if args.visible_speech_counterfactual_route_start_step >= args.num_inference_steps:
            parser.error(
                "--visible-speech-counterfactual-route-start-step must be smaller than "
                "--num-inference-steps"
            )
        if args.visible_speech_counterfactual_route_ramp_steps < 0:
            parser.error("--visible-speech-counterfactual-route-ramp-steps must be non-negative")
        if (
            not math.isfinite(args.visible_speech_counterfactual_route_lambda)
            or args.visible_speech_counterfactual_route_lambda < 0
        ):
            parser.error("--visible-speech-counterfactual-route-lambda must be finite and non-negative")
        if (
            not math.isfinite(args.visible_speech_counterfactual_spatial_prior_power)
            or args.visible_speech_counterfactual_spatial_prior_power <= 0
        ):
            parser.error(
                "--visible-speech-counterfactual-spatial-prior-power must be finite and positive"
            )
        if args.visible_speech_counterfactual_local_delta and not args.a2v_attention_capture_dir:
            parser.error(
                "--visible-speech-counterfactual-local-delta requires --a2v-attention-capture-dir"
            )
    elif (
        not args.visible_speech_a2v_null_kv_route
        and (
            args.visible_speech_counterfactual_route_start_step != 0
            or args.visible_speech_counterfactual_route_ramp_steps != 0
            or not math.isclose(args.visible_speech_counterfactual_route_lambda, 1.0)
            or args.visible_speech_counterfactual_local_delta
        )
    ):
        parser.error(
            "Counterfactual route schedule/local-delta flags require "
            "--visible-speech-counterfactual-noav-route"
        )
    if (
        args.a2v_null_kv_transition_guard_seconds > 0
        or args.a2v_null_kv_max_route_seconds > 0
    ) and not args.visible_speech_a2v_null_kv_route:
        parser.error(
            "A2V null-K/V route-dose flags require --visible-speech-a2v-null-kv-route"
        )
    if args.a2v_null_kv_modality_guidance and not args.visible_speech_a2v_null_kv_route:
        parser.error(
            "--a2v-null-kv-modality-guidance requires --visible-speech-a2v-null-kv-route"
        )
    if args.a2v_null_kv_three_state_guidance and not args.a2v_null_kv_modality_guidance:
        parser.error(
            "--a2v-null-kv-three-state-guidance requires "
            "--a2v-null-kv-modality-guidance"
        )
    if args.visible_speech_temporal_null:
        if not args.use_video_av_visible_speech_conditioning:
            parser.error(
                "--visible-speech-temporal-null requires --use-video-av-visible-speech-conditioning"
            )
        if not all(math.isclose(gain, 1.0) for gain in gains):
            parser.error("--visible-speech-temporal-null cannot be combined with non-neutral A2V gains")
        if not all(math.isclose(value, 1.0) for value in temperatures):
            parser.error("--visible-speech-temporal-null cannot be combined with query temperature")
        if args.visible_speech_null_blend_beta > 0:
            parser.error("--visible-speech-temporal-null cannot be combined with prediction null blending")
        if args.a2v_dual_suffix_start_block >= 0:
            parser.error("--visible-speech-temporal-null cannot be combined with the dual suffix")
    if args.a2v_dual_suffix_start_block >= 0:
        if not args.use_video_av_visible_speech_conditioning:
            parser.error(
                "--a2v-dual-suffix-start-block requires --use-video-av-visible-speech-conditioning"
            )
        if all(math.isclose(value, 1.0) for value in temperatures):
            parser.error("--a2v-dual-suffix-start-block requires a non-neutral state temperature")
        if args.a2v_attention_capture_dir:
            parser.error("A2V attention capture is not supported with the dual suffix")
    try:
        selective_temporal_heads = _parse_a2v_selective_temporal_heads(
            args.a2v_selective_temporal_heads
        )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.a2v_selective_temporal_mode != "none":
        if not selective_temporal_heads:
            parser.error("Selective temporal A2V requires --a2v-selective-temporal-heads")
        if not args.use_video_av_visible_speech_conditioning:
            parser.error("Selective temporal A2V requires visible-speech state conditioning")
        if not args.no_av_mask_cross_attention:
            parser.error("Selective temporal A2V currently requires --no-av-mask-cross-attention")
        if args.visible_speech_temporal_null:
            parser.error("Selective temporal A2V cannot be combined with all-head temporal null")
        if not all(math.isclose(gain, 1.0) for gain in gains):
            parser.error("Selective temporal A2V requires neutral residual gains")
        if not all(math.isclose(value, 1.0) for value in temperatures):
            parser.error("Selective temporal A2V requires neutral query temperatures")
    elif selective_temporal_heads:
        parser.error("Selective temporal heads require a non-none selective temporal mode")
    if (
        not math.isfinite(args.a2v_selective_temporal_window_seconds)
        or args.a2v_selective_temporal_window_seconds <= 0
    ):
        parser.error("Selective temporal window must be finite and positive")
    if args.a2v_attention_capture_dir and not args.no_skip_av_cross_attention:
        parser.error(
            "--a2v-attention-capture-dir requires --no-skip-av-cross-attention "
            "because skipped A2V has no attention weights"
        )
    device = torch.device("cuda:0")

    pipeline = TI2VidMultiShotPipeline(
        checkpoint_path=args.checkpoint_path,
        gemma_root=args.gemma_root,
        loras=tuple(args.lora) if args.lora else (),
        quantization=args.quantization,
        device=device,
    )

    # CSV columns:
    #   id               : output file stem
    #   text_prompt      : full structured multi-shot prompt
    #   visible_speech_state_prompt: (optional) original prompt used only to build visible-speech state
    #   shot_cut_frames  : (optional) comma-separated frame indices, e.g. "53,101,141"
    #   timestamp        : (optional) comma-separated seconds, e.g. "3.5,9.0"
    df = pd.read_csv(args.prompt)
    df = df.fillna("")
    assert "text_prompt" in df.columns, "CSV must have a 'text_prompt' column"
    if args.start_index < 0:
        parser.error("--start-index must be non-negative")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    stop_index = None if args.limit is None else args.start_index + args.limit
    df = df.iloc[args.start_index:stop_index].reset_index(drop=True)

    my_indices = [i for i in range(len(df)) if i % args.num_gpus == args.gpu_id]
    print(f"[GPU {args.gpu_id}] total {len(df)} rows, processing {len(my_indices)}")
    print(
        f"[GPU {args.gpu_id}] sparse_self_attn={not args.no_sparse_self_attention}  "
        f"sparse_cross_attn={not args.no_sparse_cross_attention}"
    )

    if args.save_latents_only:
        os.makedirs(args.latent_output_path, exist_ok=True)
    else:
        os.makedirs(args.output_path, exist_ok=True)

    for idx in my_indices:
        row    = df.iloc[idx]
        prompt = str(row["text_prompt"])
        visible_speech_state_prompt = (
            str(row["visible_speech_state_prompt"])
            if "visible_speech_state_prompt" in df.columns
            and row["visible_speech_state_prompt"]
            else None
        )
        vid_id = str(row["id"])

        if args.save_latents_only:
            manifest_path = os.path.join(args.latent_output_path, "manifests", f"{vid_id}.json")
            if os.path.isfile(manifest_path):
                print(f"[GPU {args.gpu_id}] skip existing latent bundle {vid_id}")
                continue

        shot_cut_frames: list[int] | None = None
        if "shot_cut_frames" in df.columns and row["shot_cut_frames"]:
            shot_cut_frames = [
                int(x.strip().strip("[]"))
                for x in str(row["shot_cut_frames"]).split(",")
                if x.strip().strip("[]")
            ]

        parsed_prompt = parse_prompt(prompt)
        prompt_audio_timestamps = [seg.start for seg in parsed_prompt.audio_segments[1:]]

        csv_audio_timestamps: list[float] | None = None
        if "timestamp" in df.columns and row["timestamp"]:
            csv_audio_timestamps = [
                float(x.strip().strip("[]"))
                for x in str(row["timestamp"]).split(",")
                if x.strip().strip("[]")
            ]
        audio_timestamps: list[float] | None = prompt_audio_timestamps or csv_audio_timestamps

        print(
            f"[GPU {args.gpu_id}] generating {vid_id}  "
            f"shot_cuts={shot_cut_frames}  audio_ts={audio_timestamps}"
        )

        a2v_attention_recorder = None
        if args.a2v_attention_capture_dir:
            capture_blocks = [
                int(value.strip())
                for value in args.a2v_attention_capture_blocks.split(",")
                if value.strip()
            ]
            capture_steps = [
                int(value.strip())
                for value in args.a2v_attention_capture_steps.split(",")
                if value.strip()
            ]
            a2v_attention_recorder = A2VAttentionRecorder(
                os.path.join(args.a2v_attention_capture_dir, vid_id),
                selected_blocks=capture_blocks,
                selected_steps=capture_steps,
                audio_window_seconds=args.a2v_attention_window_seconds,
                expected_duration_seconds=args.num_frames / args.frame_rate,
                query_chunk_size=args.a2v_attention_query_chunk_size,
            )

        video, audio = pipeline(
            prompt=prompt,
            negative_prompt=args.negative_prompt,
            seed=args.seed,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            frame_rate=args.frame_rate,
            num_inference_steps=args.num_inference_steps,
            video_guider_params=MultiModalGuiderParams(
                cfg_scale=args.video_cfg_guidance_scale,
                stg_scale=args.video_stg_guidance_scale,
                rescale_scale=args.video_rescale_scale,
                modality_scale=args.a2v_guidance_scale,
                skip_step=args.video_skip_step,
                stg_blocks=args.video_stg_blocks,
            ),
            audio_guider_params=MultiModalGuiderParams(
                cfg_scale=args.audio_cfg_guidance_scale,
                stg_scale=args.audio_stg_guidance_scale,
                rescale_scale=args.audio_rescale_scale,
                modality_scale=args.v2a_guidance_scale,
                skip_step=args.audio_skip_step,
                stg_blocks=args.audio_stg_blocks,
            ),
            images=args.images,
            shot_cut_frames=shot_cut_frames,
            audio_timestamps=audio_timestamps,
            use_sparse_self_attention=not args.no_sparse_self_attention,
            use_video_sparse_self_attention=(
                (not args.no_sparse_self_attention) and (not args.no_video_sparse_self_attention)
            ),
            use_video_first_frame_summary_attention=args.video_first_frame_summary_attention,
            video_first_frame_summary_attention_mode=args.video_first_frame_summary_attention_mode,
            video_first_frame_summary_previous_window_frames=(
                args.video_first_frame_summary_previous_window_frames
            ),
            use_audio_sparse_self_attention=(
                (not args.no_sparse_self_attention) and (not args.no_audio_sparse_self_attention)
            ),
            use_sparse_cross_attention=not args.no_sparse_cross_attention,
            use_av_mask_cross_attention=not args.no_av_mask_cross_attention,
            skip_av_cross_attention=not args.no_skip_av_cross_attention,
            enable_shifted_pair_head_mask=args.enable_shifted_pair_head_mask,
            shifted_pair_head_ratio=args.shifted_pair_head_ratio,
            keep_current_only_heads=args.keep_current_only_heads,
            full_attention_heads=args.full_attention_heads,
            full_attention_paired_mask=args.full_attention_paired_mask,
            shifted_pair_num_heads=args.shifted_pair_num_heads,
            cross_attn_mask_value=args.cross_attn_mask_value,
            cross_attn_mask_schedule=args.cross_attn_mask_schedule,
            cross_attn_mask_switch_ratio=args.cross_attn_mask_switch_ratio,
            av_cross_attn_mask_schedule=args.av_cross_attn_mask_schedule,
            av_cross_attn_mask_switch_ratio=args.av_cross_attn_mask_switch_ratio,
            audio_self_attn_mask_schedule=args.audio_self_attn_mask_schedule,
            audio_self_attn_mask_switch_ratio=args.audio_self_attn_mask_switch_ratio,
            use_audio_speaker_conditioning=args.use_audio_speaker_conditioning,
            use_audio_av_speaker_conditioning=args.use_audio_av_speaker_conditioning,
            max_audio_speakers=args.max_audio_speakers,
            use_video_av_visible_role_set_conditioning=(
                args.use_video_av_visible_role_set_conditioning
            ),
            video_visible_role_intervention=args.video_visible_role_intervention,
            use_video_av_visible_speech_conditioning=args.use_video_av_visible_speech_conditioning,
            visible_speech_state_prompt=visible_speech_state_prompt,
            visible_speech_state_intervention=args.visible_speech_state_intervention,
            visible_speech_state1_gain=args.visible_speech_state1_gain,
            visible_speech_state0_gain=args.visible_speech_state0_gain,
            visible_speech_state1_temperature=args.visible_speech_state1_temperature,
            visible_speech_state0_temperature=args.visible_speech_state0_temperature,
            visible_speech_null_blend_beta=args.visible_speech_null_blend_beta,
            visible_speech_counterfactual_noav_route=(
                args.visible_speech_counterfactual_noav_route
            ),
            visible_speech_counterfactual_no_speech_audio_prompt=(
                args.visible_speech_counterfactual_no_speech_audio_prompt
            ),
            visible_speech_dual_audio_latent_route=(
                args.visible_speech_dual_audio_latent_route
            ),
            visible_speech_a2v_null_kv_route=(
                args.visible_speech_a2v_null_kv_route
            ),
            a2v_null_kv_transition_guard_seconds=(
                args.a2v_null_kv_transition_guard_seconds
            ),
            a2v_null_kv_max_route_seconds=args.a2v_null_kv_max_route_seconds,
            a2v_null_kv_modality_guidance=args.a2v_null_kv_modality_guidance,
            a2v_null_kv_three_state_guidance=(
                args.a2v_null_kv_three_state_guidance
            ),
            visible_speech_counterfactual_route_start_step=(
                args.visible_speech_counterfactual_route_start_step
            ),
            visible_speech_counterfactual_route_ramp_steps=(
                args.visible_speech_counterfactual_route_ramp_steps
            ),
            visible_speech_counterfactual_route_lambda=(
                args.visible_speech_counterfactual_route_lambda
            ),
            visible_speech_counterfactual_local_delta=(
                args.visible_speech_counterfactual_local_delta
            ),
            visible_speech_counterfactual_spatial_prior_power=(
                args.visible_speech_counterfactual_spatial_prior_power
            ),
            a2v_dual_suffix_start_block=args.a2v_dual_suffix_start_block,
            visible_speech_temporal_null=args.visible_speech_temporal_null,
            a2v_selective_temporal_mode=args.a2v_selective_temporal_mode,
            a2v_selective_temporal_heads=selective_temporal_heads,
            a2v_selective_temporal_window_seconds=args.a2v_selective_temporal_window_seconds,
            a2v_attention_recorder=a2v_attention_recorder,
            return_video_latent=args.save_latents_only,
        )

        if args.save_latents_only:
            assert isinstance(video, torch.Tensor)
            manifest_path = save_latent_bundle(
                root=args.latent_output_path,
                sample_id=vid_id,
                video_latent=video,
                audio=audio,
                metadata={
                    "checkpoint_path": args.checkpoint_path,
                    "loras": [str(lora) for lora in (args.lora or [])],
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    "seed": args.seed,
                    "height": args.height,
                    "width": args.width,
                    "num_frames": args.num_frames,
                    "frame_rate": args.frame_rate,
                    "num_inference_steps": args.num_inference_steps,
                    "producer_git_commit": os.environ.get("LTX_PRODUCER_GIT_COMMIT", "unknown"),
                    "producer": "tiv_multi_csv_v4_audio_dual_audio_latent_null",
                    "method": (
                        "a2v_semantic_null_kv_offscreen_speech_temporal_dose_limited"
                        if (
                            args.a2v_null_kv_transition_guard_seconds > 0
                            or args.a2v_null_kv_max_route_seconds > 0
                        )
                        else "a2v_semantic_null_kv_offscreen_speech_only"
                    ),
                    "a2v_null_route_stats": pipeline.last_a2v_null_route_stats,
                    "video_latent_provenance": "video_state.latent immediately after denoise_audio_video",
                },
            )
            print(f"[GPU {args.gpu_id}] saved latent bundle -> {manifest_path}")
            continue

        output_path = os.path.join(args.output_path, f"{vid_id}.mp4")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        print(f"[GPU {args.gpu_id}] saved → {output_path}")
        encode_video(
            video=video,
            fps=args.frame_rate,
            audio=audio,
            output_path=output_path,
            video_chunks_number=1,
        )


if __name__ == "__main__":
    main()
