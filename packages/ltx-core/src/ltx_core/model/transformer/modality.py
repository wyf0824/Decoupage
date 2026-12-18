# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Modality:
    """
    Input data for a single modality (video or audio) in the transformer.
    Bundles the latent tokens, timestep embeddings, positional information,
    and text conditioning context for processing by the diffusion transformer.
    Attributes:
        latent: Patchified latent tokens, shape ``(B, T, D)`` where *B* is
            the batch size, *T* is the total number of tokens (noisy +
            conditioning), and *D* is the input dimension.
        timesteps: Per-token timestep embeddings, shape ``(B, T)``.
        positions: Positional coordinates, shape ``(B, 3, T)`` for video
            (time, height, width) or ``(B, 1, T)`` for audio.
        context: Text conditioning embeddings from the prompt encoder.
        enabled: Whether this modality is active in the current forward pass.
        context_mask: Optional mask for the text context tokens.
        attention_mask: Optional 2-D self-attention mask, shape ``(B, T, T)``.
            Values in ``[0, 1]`` where ``1`` = full attention and ``0`` = no
            attention. ``None`` means unrestricted (full) attention between
            all tokens. Built incrementally by conditioning items; see
            :class:`~ltx_core.conditioning.types.attention_strength_wrapper.ConditioningItemAttentionStrengthWrapper`.
        speaker_ids: Optional per-audio-token active speaker ids, shape ``(B, T)``.
            ``0`` means none/no-speech/room tone, ``1`` maps to character1, etc.
        visible_speaker_ids: Optional per-video-token active visible speaker ids,
            shape ``(B, T)``. ``0`` means silence or active speaker is off-screen.
        visible_role_mask: Optional per-video-token visible-character multi-hot,
            shape ``(B, T, N)`` where ``N`` is the configured number of role channels.
        a2v_residual_gate: Optional per-video-token A2V output gate, shape ``(B, T)``.
            It is one for silence/visible speech and zero for off-screen speech.
        a2v_query_temperature: Optional positive per-video-token A2V softmax
            temperature, shape ``(B, T)``. One preserves pretrained attention;
            values above one flatten the audio-key distribution.
        a2v_temporal_null_mask: Optional per-video-token boolean mask, shape
            ``(B, T)``. True selects the current block/step's FP32 temporal mean
            of projected audio values instead of native A2V attention.
        visible_speech_state: Optional per-video-token binary semantic state, shape
            ``(B, T)``. One means a visible character is speaking; zero means
            quiet, silence, or off-screen speech. Both values are active conditions.
        a2v_null_route_gate: Optional per-video-token semantic-null route gate,
            shape ``(B, T)``. One means active speech whose speaker is off-screen;
            zero means silence or speech whose speaker is visible.
        ref_audio_embeds: Optional per-sample ref table, shape ``(B, N, D_audio_in)``.
        ref_audio_tokens: Optional per-sample ref token table, shape ``(B, N, L, D_audio_in)``.
        ref_audio_token_mask: Optional valid-token mask for ref token table, shape ``(B, N, L)``.
            Row 0 is reserved for missing/no-speech; rows 1..N map to character ids.
        ref_audio_available: Optional availability mask for ref table rows, shape ``(B, N)``.
        ref_audio_adaln: Optional per-audio-token ref AdaLN values, shape ``(B, T, 3 * D_inner)``.
        ref_audio_prepend_tokens: Optional time-aligned reference audio condition tokens,
            shape ``(B, T_ref, D_inner)`` after projection.
        ref_audio_prepend_mask: Optional valid-token mask for reference audio prepend tokens,
            shape ``(B, T_ref)`` or routed query-prefix mask ``(B, T, T_ref)``.
        ref_audio_concat_tokens: Optional clean reference audio tokens prepended
            to the audio hidden sequence before transformer blocks.
        ref_audio_concat_mask: Optional valid-token mask for concatenated reference audio,
            shape ``(B, T_ref)``. Target queries can read these ref keys only when
            their speaker routing allows it.
    """

    latent: (
        torch.Tensor
    )  # Shape: (B, T, D) where B is the batch size, T is the number of tokens, and D is input dimension
    sigma: torch.Tensor  # Shape: (B,). Current sigma value, used for cross-attention timestep calculation.
    timesteps: torch.Tensor  # Shape: (B, T) where T is the number of timesteps
    positions: (
        torch.Tensor
    )  # Shape: (B, 3, T) for video, where 3 is the number of dimensions and T is the number of tokens
    context: torch.Tensor
    enabled: bool = True
    context_mask: torch.Tensor | None = None
    attention_mask: torch.Tensor | None = None
    av_cross_mask: torch.Tensor | None = None  # (B, 1, T_video, T_audio), stored on audio Modality
    speaker_ids: torch.Tensor | None = None
    visible_speaker_ids: torch.Tensor | None = None
    visible_role_mask: torch.Tensor | None = None
    a2v_residual_gate: torch.Tensor | None = None
    a2v_query_temperature: torch.Tensor | None = None
    a2v_temporal_null_mask: torch.Tensor | None = None
    visible_speech_state: torch.Tensor | None = None
    a2v_null_route_gate: torch.Tensor | None = None
    ref_audio_embeds: torch.Tensor | None = None
    ref_audio_tokens: torch.Tensor | None = None
    ref_audio_token_mask: torch.Tensor | None = None
    ref_audio_available: torch.Tensor | None = None
    ref_audio_adaln: torch.Tensor | None = None
    ref_audio_prepend_tokens: torch.Tensor | None = None
    ref_audio_prepend_mask: torch.Tensor | None = None
    ref_audio_concat_tokens: torch.Tensor | None = None
    ref_audio_concat_mask: torch.Tensor | None = None
