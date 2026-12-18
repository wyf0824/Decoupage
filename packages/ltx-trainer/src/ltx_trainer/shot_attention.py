# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
"""
Shot-aware sparse attention mask builders for multi-shot video/audio training.

Implements HoloCine-style sparse attention adapted for the LTX2.3 architecture:
  - Video self-attention: block-diagonal by shot (tokens within same shot attend freely)
  - Audio self-attention: block-diagonal by audio segment
  - Text cross-attention: each shot/segment's tokens only attend to global caption
    tokens + their own local caption tokens
  - AV cross-attention: each video shot only attends to temporally overlapping audio
    segments (and vice versa)

Mask conventions
----------------
  self_attn_mask  : float (T, T), nonnegative → passed as Modality.attention_mask.
                    TransformerArgsPreprocessor._prepare_self_attention_mask converts
                    this to an additive log-space bias (B, 1, T, T).

  text_cross_attn_mask : float (T_query, T_text)  additive bias with
                    0.0 = allow, large-negative = block.
                    Passed as Modality.context_mask (floating-point values are
                    returned as-is by _prepare_attention_mask → used directly as
                    additive bias in scaled_dot_product_attention).

  av_cross_mask   : float (B, 1, T_video, T_audio)  additive bias with
                    0.0 = allow, large-negative = block.
                    Stored on audio Modality.av_cross_mask.
                    v2a mask = av_cross_mask.transpose(-1, -2).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch


# ─────────────────────────────────────────────────────────────────────────────
#  Boundary helpers
# ─────────────────────────────────────────────────────────────────────────────

def video_shot_boundaries(
    shot_cut_frames: Sequence[int],
    num_latent_frames: int,
    height: int,
    width: int,
) -> list[tuple[int, int]]:
    """
    Convert shot-cut frame indices (in original video space) to token-level
    boundaries in the patchified latent sequence.

    The video latent is laid out as D × T × H × W (row-major T, H, W after
    patchification → sequence order is frame0·H·W tokens, frame1·H·W tokens …).
    Temporal compression: 8× so latent_t = ceil(frame / 8).

    Args:
        shot_cut_frames: Frame indices where new shots start, e.g. [53, 101, 141].
            These are *exclusive* boundaries (shot 0 = [0, cut0), shot 1 = [cut0, cut1) …)
        num_latent_frames: Total latent T dimension.
        height: Latent spatial height H.
        width:  Latent spatial width  W.

    Returns:
        List of (start_token, end_token) for each shot (exclusive end).
    """
    total_tokens = num_latent_frames * height * width

    cuts_latent = [0]
    for f in shot_cut_frames:
        t = math.ceil(f / 8)
        pos = t * height * width
        if 0 < pos < total_tokens:
            cuts_latent.append(pos)
    cuts_latent.append(total_tokens)

    # Deduplicate and sort
    cuts_latent = sorted(set(cuts_latent))

    return [(cuts_latent[i], cuts_latent[i + 1]) for i in range(len(cuts_latent) - 1)]


def audio_shot_boundaries(
    audio_timestamps: Sequence[float],
    audio_seq_len: int,
) -> list[tuple[int, int]]:
    """
    Convert audio segment timestamp boundaries to token-level boundaries in the
    patchified audio latent sequence.

    Each audio latent frame = 0.04 s (25 fps).  Segment boundary at time t
    maps to latent index int(t / 0.04) (floor).

    Args:
        audio_timestamps: Time-boundary values in seconds, e.g. [3.5, 9.0].
            These mark the *start* of new segments (exclusive boundary of the
            previous one).
        audio_seq_len: Total audio sequence length T.

    Returns:
        List of (start_token, end_token) for each audio segment (exclusive end).
    """
    cuts = [0]
    for ts in audio_timestamps:
        idx = math.ceil(ts / 0.04)
        if 0 < idx < audio_seq_len:
            cuts.append(idx)
    cuts.append(audio_seq_len)

    cuts = sorted(set(cuts))

    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


# ─────────────────────────────────────────────────────────────────────────────
#  Self-attention sparse mask
# ─────────────────────────────────────────────────────────────────────────────

def build_shot_self_attn_mask(
    boundaries: list[tuple[int, int]],
    total_seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Build a (T, T) sparse self-attention mask where tokens belonging to *different*
    shots are fully blocked.

    The returned mask uses the [0, 1] convention required by Modality.attention_mask:
        1.0  →  allow attention  (same shot)
        0.0  →  block attention  (different shot)

    TransformerArgsPreprocessor._prepare_self_attention_mask will convert this to an
    additive log-space bias of shape (B, 1, T, T).

    Args:
        boundaries:    List of (start, end) token-index pairs per shot.
        total_seq_len: Total sequence length T.
        device / dtype: Target placement.

    Returns:
        Float tensor of shape (T, T).
    """
    mask = torch.zeros(total_seq_len, total_seq_len, device=device, dtype=dtype)
    for start, end in boundaries:
        mask[start:end, start:end] = 1.0
    return mask


def build_holocine_first_frame_self_attn_mask(
    boundaries: list[tuple[int, int]],
    total_seq_len: int,
    tokens_per_frame: int,
    device: torch.device,
    dtype: torch.dtype,
    causal: bool = False,
    previous_window_frames: int = 0,
) -> torch.Tensor:
    """
    Build HoloCine-style video self-attention weights.

    Each shot's queries can attend to:
        1. Every token in the same shot.
        2. The first latent frame's spatial tokens from every shot, or only
           the current and preceding shots when ``causal=True``.
        3. Optionally, a contiguous window immediately preceding the current
           shot boundary. This adds short-range temporal context across cuts
           without restoring full inter-shot attention.

    HoloCine concatenates ``[K_i; K_global]``, so the current shot's first-frame
    K/V tokens occur twice.  This mask reproduces that duplication exactly
    without materializing duplicate K/V: those positions receive weight 2.0,
    which TransformerArgsPreprocessor converts to an additive ``log(2)`` bias.
    All other visible positions receive 1.0, and blocked positions receive 0.0.

    Args:
        boundaries:      List of (start, end) token-index pairs per shot.
        total_seq_len:   Total video token sequence length.
        tokens_per_frame: Number of spatial tokens in one latent frame (H * W).
        device / dtype:   Target placement.
        causal:           Exclude future-shot summaries from each query shot.
        previous_window_frames:
            Number of latent frames immediately before each shot boundary that
            remain visible. Zero preserves the original summary-only behavior.

    Returns:
        Float tensor of shape (T, T), interpreted as multiplicative attention
        weights before conversion to additive log-space bias.
    """
    if tokens_per_frame <= 0:
        raise ValueError(f"tokens_per_frame must be positive, got {tokens_per_frame}")
    if previous_window_frames < 0:
        raise ValueError(
            f"previous_window_frames must be nonnegative, got {previous_window_frames}"
        )

    mask = torch.zeros(total_seq_len, total_seq_len, device=device, dtype=dtype)
    previous_window_tokens = previous_window_frames * tokens_per_frame
    summary_ranges = [
        (start, min(start + tokens_per_frame, end))
        for start, end in boundaries
        if start < end
    ]

    for shot_index, (query_start, query_end) in enumerate(boundaries):
        if query_start >= query_end:
            continue

        # Full intra-shot context.
        mask[query_start:query_end, query_start:query_end] = 1.0

        # Global bank: all summaries, or the causal prefix through this shot.
        visible_summaries = summary_ranges[: shot_index + 1] if causal else summary_ranges
        for summary_start, summary_end in visible_summaries:
            mask[query_start:query_end, summary_start:summary_end] = 1.0

        # Short causal context across the incoming shot boundary.
        if previous_window_tokens > 0 and query_start > 0:
            window_start = max(0, query_start - previous_window_tokens)
            mask[query_start:query_end, window_start:query_start] = 1.0

        # Current first frame occurs in both local context and the global bank.
        own_summary_end = min(query_start + tokens_per_frame, query_end)
        mask[query_start:query_end, query_start:own_summary_end] = 2.0

    return mask


def split_token_boundaries_into_chunks(
    boundaries: list[tuple[int, int]],
    tokens_per_chunk: int,
) -> list[tuple[int, int]]:
    """Split contiguous shot spans into chunks without crossing a shot boundary."""
    if tokens_per_chunk <= 0:
        raise ValueError(f"tokens_per_chunk must be positive, got {tokens_per_chunk}")

    chunks: list[tuple[int, int]] = []
    for start, end in boundaries:
        if start < 0 or end < start:
            raise ValueError(f"Invalid token boundary ({start}, {end})")
        chunk_start = start
        while chunk_start < end:
            chunk_end = min(chunk_start + tokens_per_chunk, end)
            chunks.append((chunk_start, chunk_end))
            chunk_start = chunk_end
    return chunks


def build_causalcine_teacher_forcing_self_attn_mask(
    chunk_boundaries: list[tuple[int, int]],
    single_sequence_length: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build CausalCine Stage-1 parallel teacher-forcing self-attention.

    The packed sequence is ``[clean chunks 1..N; noisy chunks 1..N]``. Its
    four attention quadrants are:

    - clean -> clean: causal by chunk, including the current clean chunk;
    - noisy -> clean: preceding clean chunks only;
    - noisy -> noisy: the matching noisy chunk only;
    - clean -> noisy: fully blocked.

    The returned mask uses the multiplicative ``1 = visible, 0 = blocked``
    convention expected by ``Modality.attention_mask``.
    """
    if single_sequence_length <= 0:
        raise ValueError(
            f"single_sequence_length must be positive, got {single_sequence_length}"
        )
    if not chunk_boundaries:
        raise ValueError("chunk_boundaries must not be empty")

    expected_start = 0
    for start, end in chunk_boundaries:
        if start != expected_start or end <= start or end > single_sequence_length:
            raise ValueError(
                "chunk_boundaries must be contiguous, non-empty, and cover the "
                f"single sequence; got ({start}, {end}) after {expected_start}"
            )
        expected_start = end
    if expected_start != single_sequence_length:
        raise ValueError(
            f"chunk_boundaries end at {expected_start}, expected {single_sequence_length}"
        )

    packed_length = 2 * single_sequence_length
    mask = torch.zeros(packed_length, packed_length, device=device, dtype=dtype)

    for chunk_start, chunk_end in chunk_boundaries:
        clean_query = slice(chunk_start, chunk_end)
        noisy_query = slice(
            single_sequence_length + chunk_start,
            single_sequence_length + chunk_end,
        )

        # Clean context is itself causal by chunk.
        mask[clean_query, :chunk_end] = 1.0

        # A noisy target cannot read its matching clean target, only history.
        if chunk_start > 0:
            mask[noisy_query, :chunk_start] = 1.0

        # Tokens inside the current noisy chunk denoise jointly.
        mask[
            noisy_query,
            single_sequence_length + chunk_start : single_sequence_length + chunk_end,
        ] = 1.0

    return mask


def duplicate_causalcine_text_cross_attn_mask(
    context_mask: torch.Tensor,
    single_sequence_length: int,
) -> torch.Tensor:
    """Duplicate a query-dependent text mask for clean/noisy packed queries.

    Plain prompt masks have shape ``(B, T_text)`` and broadcast over queries, so
    they do not need duplication. Sparse per-shot masks have shape
    ``(B, T_query, T_text)`` or ``(B, 1, T_query, T_text)``; their query axis is
    always the penultimate dimension.
    """
    if context_mask.ndim < 3:
        return context_mask
    if context_mask.shape[-2] != single_sequence_length:
        raise ValueError(
            "CausalCine text cross-attention mask query length "
            f"{context_mask.shape[-2]} does not match video length "
            f"{single_sequence_length}"
        )
    return torch.cat([context_mask, context_mask], dim=-2)


# ─────────────────────────────────────────────────────────────────────────────
#  Text cross-attention per-shot mask
# ─────────────────────────────────────────────────────────────────────────────

_CROSS_ATTN_BLOCK_VAL = -1e4


def build_text_cross_attn_mask(
    shot_boundaries: list[tuple[int, int]],
    text_global_start: int,
    text_global_end: int,
    text_shot_ranges: list[tuple[int, int]],
    T_query: int,
    T_text: int,
    device: torch.device,
    dtype: torch.dtype,
    text_total_valid: int | None = None,
    mask_value: float = _CROSS_ATTN_BLOCK_VAL,
) -> torch.Tensor:
    """
    Build a (T_query, T_text) additive attention bias for per-shot text
    cross-attention.

    Each shot's query tokens are allowed to attend to:
        1. Global-caption text tokens  [text_global_start : text_global_end)
        2. Their own shot-local text tokens  text_shot_ranges[shot_idx]
        3. Learnable register positions  [text_total_valid : T_text)
           — open to ALL query tokens when text_total_valid is provided.

    Tokens outside these ranges receive ``mask_value`` (default -1e4 = hard
    block; use smaller values like -3 or -5 for soft masking).

    Args:
        shot_boundaries:   List of (q_start, q_end) for each shot.
        text_global_start: Start index of global-caption tokens.
        text_global_end:   End index (exclusive) of global-caption tokens.
        text_shot_ranges:  List of (t_start, t_end) per shot's local tokens.
        T_query:           Total query sequence length.
        T_text:            Total text context sequence length (= max_length).
        device / dtype:    Target placement.
        text_total_valid:  Number of real (non-register) text tokens.
        mask_value:        Additive bias for blocked positions. -1e4 = hard
                           block; -3 to -5 = soft mask (weak attention leaks).

    Returns:
        Float tensor of shape (T_query, T_text).
    """
    bias = torch.full((T_query, T_text), mask_value, device=device, dtype=dtype)

    # ── 1. Global caption tokens — open to every query token ─────────────────
    if text_global_start < text_global_end:
        bias[:, text_global_start:text_global_end] = 0.0

    # ── 2. Per-shot local text — open only to the matching shot's queries ─────
    for shot_idx, (q_start, q_end) in enumerate(shot_boundaries):
        if shot_idx < len(text_shot_ranges):
            t_start, t_end = text_shot_ranges[shot_idx]
            if t_start < t_end:
                bias[q_start:q_end, t_start:t_end] = 0.0

    # ── 3. Register positions — open to ALL queries (match pre-training) ──────
    if text_total_valid is not None and text_total_valid < T_text:
        bias[:, text_total_valid:] = 0.0

    return bias


def build_cross_attn_mask_from_batch(
    shot_boundaries: list[tuple[int, int]],
    text_global_start: int,
    text_global_end: int,
    text_shot_ranges: list[tuple[int, int]],
    T_query: int,
    T_text: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    text_total_valid: int | None = None,
    mask_value: float = _CROSS_ATTN_BLOCK_VAL,
) -> torch.Tensor:
    """
    Build a batched cross-attention bias of shape (B, 1, T_query, T_text).

    Args:
        text_total_valid: Passed through to build_text_cross_attn_mask.
        mask_value:       Additive bias for blocked positions (-1e4 = hard, -3 to -5 = soft).

    Returns:
        Float tensor of shape (B, 1, T_query, T_text).
    """
    single = build_text_cross_attn_mask(
        shot_boundaries=shot_boundaries,
        text_global_start=text_global_start,
        text_global_end=text_global_end,
        text_shot_ranges=text_shot_ranges,
        T_query=T_query,
        T_text=T_text,
        device=device,
        dtype=dtype,
        text_total_valid=text_total_valid,
        mask_value=mask_value,
    )
    # Expand to (B, 1, T_query, T_text)
    return single.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, T_query, T_text).contiguous()


# ─────────────────────────────────────────────────────────────────────────────
#  Audio-Video cross-attention temporal overlap mask
# ─────────────────────────────────────────────────────────────────────────────

def build_av_cross_attn_mask(
    video_boundaries: list[tuple[int, int]],
    audio_boundaries: list[tuple[int, int]],
    shot_cut_frames: Sequence[int],
    audio_timestamps: Sequence[float],
    fps: float,
    video_seq_len: int,
    audio_seq_len: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Build a (B, 1, T_video, T_audio) additive bias for audio-video cross-attention
    based on temporal overlap between video shots and audio segments.

    A video shot and an audio segment are allowed to attend to each other iff
    their time ranges overlap.  All other pairs are blocked with -1e4.

    Stored on audio Modality.av_cross_mask:
      - a2v (Q=video, K/V=audio): use mask directly
      - v2a (Q=audio, K/V=video): use mask.transpose(-1, -2)

    Args:
        video_boundaries:  Token-level shot boundaries from video_shot_boundaries().
        audio_boundaries:  Token-level segment boundaries from audio_shot_boundaries().
        shot_cut_frames:   Original frame indices of shot cuts (exclusive start of each new shot).
        audio_timestamps:  Segment boundary times in seconds (exclusive start of each new segment).
        fps:               Video frame rate (frames per second).
        video_seq_len:     Total video token sequence length T_video.
        audio_seq_len:     Total audio token sequence length T_audio.
        batch_size:        Batch size B.
        device / dtype:    Target placement.

    Returns:
        Float tensor of shape (B, 1, T_video, T_audio) with values in {0.0, -1e4}.
    """
    mask = torch.full((video_seq_len, audio_seq_len), _CROSS_ATTN_BLOCK_VAL, device=device, dtype=dtype)

    frame_time_cuts = [0.0] + [f / fps for f in shot_cut_frames] + [float("inf")]
    audio_time_cuts = [0.0] + list(audio_timestamps) + [float("inf")]

    for i, (vs, ve) in enumerate(video_boundaries):
        v_t_start = frame_time_cuts[i]
        v_t_end = frame_time_cuts[i + 1]
        for j, (as_, ae) in enumerate(audio_boundaries):
            a_t_start = audio_time_cuts[j]
            a_t_end = audio_time_cuts[j + 1]
            # Allow attention iff time ranges overlap
            if v_t_start < a_t_end and a_t_start < v_t_end:
                mask[vs:ve, as_:ae] = 0.0

    return mask.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, video_seq_len, audio_seq_len).contiguous()


# ─────────────────────────────────────────────────────────────────────────────
#  Per-head shifted-pair cross-attention mask (for audio text cross-attn)
# ─────────────────────────────────────────────────────────────────────────────

def build_shifted_pair_cross_attn_mask(
    shot_boundaries: list[tuple[int, int]],
    text_global_start: int,
    text_global_end: int,
    text_shot_ranges: list[tuple[int, int]],
    T_query: int,
    T_text: int,
    batch_size: int,
    num_heads: int,
    shifted_pair_head_ratio: float = 0.5,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
    text_total_valid: int | None = None,
    keep_current_only_heads: bool = False,
    full_attention_heads: bool = False,
    full_attention_paired_mask: bool = False,
    mask_value: float = _CROSS_ATTN_BLOCK_VAL,
) -> torch.Tensor:
    """Build a per-head shifted-pair cross-attention mask.

    Returns ``(B, H, T_query, T_text)`` where *H* = ``num_heads``.
    Unlike ``build_cross_attn_mask_from_batch`` which returns
    ``(B, 1, T_query, T_text)`` and broadcasts over all heads, this
    function produces a genuine per-head mask so that different head
    groups can attend to different segment pairings.

    Heads are split into groups that merge adjacent segments differently,
    ensuring **every boundary between consecutive segments is covered by
    at least one head group**.  This mitigates "tail swallowing" at
    segment boundaries in long audio / dialogue generation.

    Group layout (``keep_current_only_heads=False``, ``full_attention_heads=False``):
      Even-pair heads (first half): pairs (0,1), (2,3), (4,5), …
        Trailing odd segment (if any) stays solo.
      Shifted-pair heads (second half): solo segment 0, then pairs
        (1,2), (3,4), (5,6), …  Trailing odd segment stays solo.

    Group layout (``keep_current_only_heads=True``):
      Current-only heads (50 %): original A_i → T_i hard mask.
      Even-pair heads (25 %): as above.
      Shifted-pair heads (25 %): as above.

    Group layout (``full_attention_heads=True``):
      Full-attention heads (50 %): no mask — all text visible.
      Remaining heads (50 %) depend on ``full_attention_paired_mask``:
        False (default): all single hard mask (A_i → T_i).
        True:            even-pair (25 %) + shifted-pair (25 %).

    ``keep_current_only_heads`` and ``full_attention_heads`` are mutually
    exclusive.

    Global text tokens and register tokens are always visible to **all**
    heads and all query tokens.
    """
    if keep_current_only_heads and full_attention_heads:
        raise ValueError("keep_current_only_heads and full_attention_heads are mutually exclusive")

    n_segments = len(shot_boundaries)

    # ── Compute head group sizes ──────────────────────────────────────────
    if keep_current_only_heads:
        n_current = num_heads // 2
        n_full = 0
        remaining = num_heads - n_current
        n_even = remaining // 2
        n_shifted = remaining - n_even
    elif full_attention_heads:
        n_current = 0
        n_full = num_heads // 2
        remaining = num_heads - n_full
        if full_attention_paired_mask:
            n_even = remaining // 2
            n_shifted = remaining - n_even
        else:
            n_current = remaining
            n_even = 0
            n_shifted = 0
    else:
        n_current = 0
        n_full = 0
        n_even = int(num_heads * shifted_pair_head_ratio)
        n_shifted = num_heads - n_even

    # ── Helper: fill segment patterns into a 2-D mask ─────────────────────
    def _fill_current_only(mask_2d: torch.Tensor) -> None:
        """Original A_i → T_i hard mask."""
        for seg_idx, (q_start, q_end) in enumerate(shot_boundaries):
            if seg_idx < len(text_shot_ranges):
                t_s, t_e = text_shot_ranges[seg_idx]
                if t_s < t_e:
                    mask_2d[q_start:q_end, t_s:t_e] = 0.0

    def _fill_even_pair(mask_2d: torch.Tensor) -> None:
        """Even-pair: (0,1), (2,3), (4,5), … with trailing solo."""
        seg_idx = 0
        while seg_idx < n_segments:
            if seg_idx + 1 < n_segments:
                q_start = shot_boundaries[seg_idx][0]
                q_end = shot_boundaries[seg_idx + 1][1]
                for seg in (seg_idx, seg_idx + 1):
                    if seg < len(text_shot_ranges):
                        t_s, t_e = text_shot_ranges[seg]
                        if t_s < t_e:
                            mask_2d[q_start:q_end, t_s:t_e] = 0.0
                seg_idx += 2
            else:
                q_start, q_end = shot_boundaries[seg_idx]
                if seg_idx < len(text_shot_ranges):
                    t_s, t_e = text_shot_ranges[seg_idx]
                    if t_s < t_e:
                        mask_2d[q_start:q_end, t_s:t_e] = 0.0
                seg_idx += 1

    def _fill_shifted_pair(mask_2d: torch.Tensor) -> None:
        """Shifted-pair: solo 0, then (1,2), (3,4), … with trailing solo."""
        if n_segments > 0:
            seg = 0
            q_start, q_end = shot_boundaries[seg]
            if seg < len(text_shot_ranges):
                t_s, t_e = text_shot_ranges[seg]
                if t_s < t_e:
                    mask_2d[q_start:q_end, t_s:t_e] = 0.0

        seg_idx = 1
        while seg_idx < n_segments:
            if seg_idx + 1 < n_segments:
                q_start = shot_boundaries[seg_idx][0]
                q_end = shot_boundaries[seg_idx + 1][1]
                for seg in (seg_idx, seg_idx + 1):
                    if seg < len(text_shot_ranges):
                        t_s, t_e = text_shot_ranges[seg]
                        if t_s < t_e:
                            mask_2d[q_start:q_end, t_s:t_e] = 0.0
                seg_idx += 2
            else:
                q_start, q_end = shot_boundaries[seg_idx]
                if seg_idx < len(text_shot_ranges):
                    t_s, t_e = text_shot_ranges[seg_idx]
                    if t_s < t_e:
                        mask_2d[q_start:q_end, t_s:t_e] = 0.0
                seg_idx += 1

    def _add_global_and_registers(mask_2d: torch.Tensor) -> None:
        if text_global_start < text_global_end:
            mask_2d[:, text_global_start:text_global_end] = 0.0
        if text_total_valid is not None and text_total_valid < T_text:
            mask_2d[:, text_total_valid:] = 0.0

    # ── Build per-group masks and stack ───────────────────────────────────
    group_masks: list[torch.Tensor] = []

    if full_attention_heads and n_full > 0:
        full_mask = torch.zeros((T_query, T_text), device=device, dtype=dtype)
        group_masks.append(full_mask.unsqueeze(0).expand(n_full, -1, -1))

    if n_current > 0:
        current_mask = torch.full((T_query, T_text), mask_value, device=device, dtype=dtype)
        _fill_current_only(current_mask)
        _add_global_and_registers(current_mask)
        group_masks.append(current_mask.unsqueeze(0).expand(n_current, -1, -1))

    if n_even > 0:
        even_mask = torch.full((T_query, T_text), mask_value, device=device, dtype=dtype)
        _fill_even_pair(even_mask)
        _add_global_and_registers(even_mask)
        group_masks.append(even_mask.unsqueeze(0).expand(n_even, -1, -1))

    if n_shifted > 0:
        shifted_mask = torch.full((T_query, T_text), mask_value, device=device, dtype=dtype)
        _fill_shifted_pair(shifted_mask)
        _add_global_and_registers(shifted_mask)
        group_masks.append(shifted_mask.unsqueeze(0).expand(n_shifted, -1, -1))

    # (H, T_query, T_text)
    mask = torch.cat(group_masks, dim=0)

    # (B, H, T_query, T_text)
    return mask.unsqueeze(0).expand(batch_size, -1, -1, -1).contiguous()
