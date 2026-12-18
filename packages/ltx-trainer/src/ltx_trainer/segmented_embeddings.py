# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
"""
Utilities for loading and concatenating segmented embeddings.

This module provides functions to load the segmented embeddings created by
process_captions2.py and reconstruct full embeddings for training.

Supported segment types:
- vision_global: Shared visual context (characters, locations, lighting)
- speech_global: Shared speech context (voice descriptions)
- sound_global: Shared sound context (ambient sounds, music)
- shot_N_local: Per-shot specific visual descriptions
- speech_N_local: Per-segment specific speech content (with timing info)
- sound_N_local: Per-segment specific sound content (with timing info)

Usage in DataLoader:
    from ltx_trainer.segmented_embeddings import SegmentedEmbeddingLoader

    loader = SegmentedEmbeddingLoader(max_length=1024, device="cuda")

    # For a specific video shot
    embeds = loader.load_for_shot(path, shot_id=1)

    # For audio at a specific time
    embeds = loader.load_for_audio_at_time(path, time=2.5)

    # Get audio segment info (timing)
    segments = loader.get_audio_segments(path)
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch


@dataclass
class AudioSegmentInfo:
    """Info about a single audio segment."""
    key: str  # e.g., "speech_0_local"
    kind: str  # "speech" or "sound"
    start: float
    end: float
    speaker_or_source: str | None
    video_embeds: torch.Tensor | None = None
    audio_embeds: torch.Tensor | None = None


@dataclass
class SegmentedEmbeddings:
    """Container for loaded segmented embeddings."""

    vision_global: dict | None = None
    speech_global: dict | None = None
    sound_global: dict | None = None
    shot_locals: dict[int, dict] = field(default_factory=dict)  # shot_id -> embedding dict
    speech_locals: dict[int, dict] = field(default_factory=dict)  # speech_idx -> embedding dict
    sound_locals: dict[int, dict] = field(default_factory=dict)  # sound_idx -> embedding dict
    metadata: dict = field(default_factory=dict)
    source_path: Path | None = None
    is_legacy_flat: bool = False  # True when loaded from old flat-format .pt files


def load_segmented_embeddings(path: Path | str) -> SegmentedEmbeddings:
    """
    Load segmented embeddings from a .segmented.pt file.

    Also handles the legacy flat format that contains only
    ``video_prompt_embeds`` / ``audio_prompt_embeds`` / ``prompt_attention_mask``
    (no ``__``-delimited segment keys).  In that case the entire embedding is
    treated as ``vision_global`` so callers can load it without special-casing
    the format.

    Args:
        path: Path to the .segmented.pt file

    Returns:
        SegmentedEmbeddings container with all segments
    """
    path = Path(path)
    data = torch.load(path, map_location="cpu")

    vision_global = None
    speech_global = None
    sound_global = None
    shot_locals: dict[int, dict] = {}
    speech_locals: dict[int, dict] = {}
    sound_locals: dict[int, dict] = {}
    metadata = data.get("_metadata", {})

    # ── Detect legacy flat format (no ``__``-delimited segment keys) ──────────
    has_segment_keys = any("__" in k for k in data if k != "_metadata")
    if not has_segment_keys and "video_prompt_embeds" in data:
        # Legacy format: a single pre-padded embedding tensor for the whole clip.
        # Expose it as vision_global so load_for_shot / get_shot_ids still work
        # (shot_locals will be empty, which callers treat as "single-shot, no
        # per-shot local").
        video = data["video_prompt_embeds"]
        if video.dim() == 3:
            video = video.squeeze(0)  # [max_length, D]
        audio = data.get("audio_prompt_embeds")
        if audio is not None and audio.dim() == 3:
            audio = audio.squeeze(0)
        mask = data.get("prompt_attention_mask")
        if mask is not None and mask.dim() == 2:
            mask = mask.squeeze(0)
        vision_global = {"video_embeds": video, "audio_embeds": audio, "mask": mask}
        return SegmentedEmbeddings(
            vision_global=vision_global,
            source_path=path,
            is_legacy_flat=True,
        )

    for key, value in data.items():
        if key == "_metadata":
            continue

        if "__" not in key:
            continue

        base_name, field_name = key.rsplit("__", 1)

        # Determine which segment dict to use
        target = None

        if base_name == "vision_global":
            if vision_global is None:
                vision_global = {}
            target = vision_global
        elif base_name == "speech_global":
            if speech_global is None:
                speech_global = {}
            target = speech_global
        elif base_name == "sound_global":
            if sound_global is None:
                sound_global = {}
            target = sound_global
        elif base_name.startswith("shot_") and base_name.endswith("_local"):
            # Extract shot ID from "shot_N_local"
            shot_id = int(base_name.split("_")[1])
            if shot_id not in shot_locals:
                shot_locals[shot_id] = {}
            target = shot_locals[shot_id]
        elif base_name.startswith("speech_") and base_name.endswith("_local"):
            # Extract speech index from "speech_N_local"
            speech_idx = int(base_name.split("_")[1])
            if speech_idx not in speech_locals:
                speech_locals[speech_idx] = {}
            target = speech_locals[speech_idx]
        elif base_name.startswith("sound_") and base_name.endswith("_local"):
            # Extract sound index from "sound_N_local"
            sound_idx = int(base_name.split("_")[1])
            if sound_idx not in sound_locals:
                sound_locals[sound_idx] = {}
            target = sound_locals[sound_idx]

        if target is None:
            continue

        # Store field value
        if field_name == "video":
            target["video_embeds"] = value
        elif field_name == "audio":
            target["audio_embeds"] = value if value is not None and value.numel() > 0 else None
        elif field_name == "mask":
            target["mask"] = value
        elif field_name == "text":
            target["text"] = value

    return SegmentedEmbeddings(
        vision_global=vision_global,
        speech_global=speech_global,
        sound_global=sound_global,
        shot_locals=shot_locals,
        speech_locals=speech_locals,
        sound_locals=sound_locals,
        metadata=metadata,
        source_path=path,
    )


class SegmentedEmbeddingLoader:
    """
    Utility class for loading and concatenating segmented embeddings.

    Handles padding, device placement, and dtype conversion automatically.
    """

    def __init__(
        self,
        max_length: int = 1024,
        device: str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ):
        """
        Args:
            max_length: Maximum sequence length (will pad to this)
            device: Target device for output tensors
            dtype: Target dtype for output tensors
        """
        self.max_length = max_length
        self.device = device
        self.dtype = dtype

    def _concat_segments(
        self,
        segments: list[dict],
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """
        Concatenate multiple segments and apply left padding.

        Args:
            segments: List of segment dicts with video_embeds, audio_embeds, mask

        Returns:
            (video_embeds, audio_embeds, mask) tensors with left padding
        """
        video_parts = []
        audio_parts = []
        total_len = 0

        for seg in segments:
            video = seg.get("video_embeds")
            audio = seg.get("audio_embeds")

            if video is not None:
                video_parts.append(video.to(device=self.device, dtype=self.dtype))
                total_len += video.shape[0]

                if audio is not None:
                    audio_parts.append(audio.to(device=self.device, dtype=self.dtype))

        if not video_parts:
            raise ValueError("No valid video embeddings in segments")

        # Concatenate
        video_embeds = torch.cat(video_parts, dim=0)
        audio_embeds = torch.cat(audio_parts, dim=0) if audio_parts else None
        mask = torch.ones(total_len, dtype=torch.int64, device=self.device)

        # Left padding
        if total_len < self.max_length:
            pad_len = self.max_length - total_len

            video_embeds = torch.cat([
                torch.zeros(pad_len, video_embeds.shape[1], dtype=self.dtype, device=self.device),
                video_embeds
            ], dim=0)

            if audio_embeds is not None:
                audio_embeds = torch.cat([
                    torch.zeros(pad_len, audio_embeds.shape[1], dtype=self.dtype, device=self.device),
                    audio_embeds
                ], dim=0)

            mask = torch.cat([
                torch.zeros(pad_len, dtype=torch.int64, device=self.device),
                mask
            ], dim=0)

        elif total_len > self.max_length:
            # Truncate from left (keep most recent context)
            video_embeds = video_embeds[-self.max_length:]
            if audio_embeds is not None:
                audio_embeds = audio_embeds[-self.max_length:]
            mask = mask[-self.max_length:]

        return video_embeds, audio_embeds, mask

    def load_for_shot(
        self,
        path: Path | str,
        shot_id: int,
        include_speech: bool = False,
        include_sound: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Load and concatenate embeddings for a specific video shot.

        Order: vision_global + [speech_global] + [sound_global] + shot_N_local

        Args:
            path: Path to .segmented.pt file
            shot_id: Which shot to load
            include_speech: Include speech_global in concatenation
            include_sound: Include sound_global in concatenation

        Returns:
            {
                "video_prompt_embeds": [1, max_length, D],
                "audio_prompt_embeds": [1, max_length, D_audio] or None,
                "prompt_attention_mask": [1, max_length],
            }
        """
        segs = load_segmented_embeddings(path)

        # Legacy flat format: the entire embedding is pre-padded to max_length and
        # stored in vision_global.  Return it directly to preserve the original
        # padding mask (do NOT pass through _concat_segments, which would rebuild
        # the mask as all-ones).
        if segs.is_legacy_flat and segs.vision_global is not None:
            g = segs.vision_global
            video = g["video_embeds"].to(device=self.device, dtype=self.dtype)
            audio = g.get("audio_embeds")
            if audio is not None:
                audio = audio.to(device=self.device, dtype=self.dtype)
            mask = g.get("mask")
            if mask is not None:
                mask = mask.to(device=self.device)
            else:
                mask = torch.ones(video.shape[0], dtype=torch.int64, device=self.device)
            return {
                "video_prompt_embeds": video.unsqueeze(0),
                "audio_prompt_embeds": audio.unsqueeze(0) if audio is not None else None,
                "prompt_attention_mask": mask.unsqueeze(0),
            }

        segments = []

        if segs.vision_global is not None:
            segments.append(segs.vision_global)

        if include_speech and segs.speech_global is not None:
            segments.append(segs.speech_global)

        if include_sound and segs.sound_global is not None:
            segments.append(segs.sound_global)

        if shot_id in segs.shot_locals:
            segments.append(segs.shot_locals[shot_id])
        elif segs.shot_locals:
            # There ARE shot locals, but the requested shot is missing.
            raise ValueError(
                f"Shot {shot_id} not found in {path}. Available: {list(segs.shot_locals.keys())}"
            )
        # else: no shot locals at all (legacy flat format or single-shot file
        # without per-shot locals) – proceed with globals only.

        video_embeds, audio_embeds, mask = self._concat_segments(segments)

        return {
            "video_prompt_embeds": video_embeds.unsqueeze(0),
            "audio_prompt_embeds": audio_embeds.unsqueeze(0) if audio_embeds is not None else None,
            "prompt_attention_mask": mask.unsqueeze(0),
        }

    def load_for_audio_at_time(
        self,
        path: Path | str,
        time: float,
        include_vision: bool = True,
    ) -> dict[str, torch.Tensor]:
        """
        Load and concatenate embeddings for audio at a specific time.

        Finds the audio segment(s) active at the given time and concatenates:
        vision_global + speech_global + sound_global + [active speech/sound local]

        Args:
            path: Path to .segmented.pt file
            time: Time in seconds
            include_vision: Include vision_global in concatenation

        Returns:
            Same format as load_for_shot
        """
        segs = load_segmented_embeddings(path)
        segments = []

        # Add global segments
        if include_vision and segs.vision_global is not None:
            segments.append(segs.vision_global)

        if segs.speech_global is not None:
            segments.append(segs.speech_global)

        if segs.sound_global is not None:
            segments.append(segs.sound_global)

        # Find active audio local segments at this time
        audio_segments_info = segs.metadata.get("audio_segments", [])

        for info in audio_segments_info:
            start = info.get("start", 0)
            end = info.get("end", float("inf"))
            key = info.get("key", "")

            # Check if this segment is active at the given time
            if start <= time < end:
                # Extract the segment dict
                if key.startswith("speech_"):
                    idx = int(key.split("_")[1])
                    if idx in segs.speech_locals:
                        segments.append(segs.speech_locals[idx])
                elif key.startswith("sound_"):
                    idx = int(key.split("_")[1])
                    if idx in segs.sound_locals:
                        segments.append(segs.sound_locals[idx])

        if not segments:
            raise ValueError(f"No audio segments found at time {time} in {path}")

        video_embeds, audio_embeds, mask = self._concat_segments(segments)

        return {
            "video_prompt_embeds": video_embeds.unsqueeze(0),
            "audio_prompt_embeds": audio_embeds.unsqueeze(0) if audio_embeds is not None else None,
            "prompt_attention_mask": mask.unsqueeze(0),
        }

    def load_for_audio(
        self,
        path: Path | str,
        include_vision: bool = True,
        include_locals: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Load and concatenate embeddings for audio conditioning.

        Order: [vision_global] + speech_global + sound_global + [all local audio segments]

        Args:
            path: Path to .segmented.pt file
            include_vision: Include vision_global in concatenation
            include_locals: Include all speech/sound local segments

        Returns:
            Same format as load_for_shot
        """
        segs = load_segmented_embeddings(path)
        segments = []

        if include_vision and segs.vision_global is not None:
            segments.append(segs.vision_global)

        if segs.speech_global is not None:
            segments.append(segs.speech_global)

        if segs.sound_global is not None:
            segments.append(segs.sound_global)

        if include_locals:
            # Add all speech locals in order
            for idx in sorted(segs.speech_locals.keys()):
                segments.append(segs.speech_locals[idx])

            # Add all sound locals in order
            for idx in sorted(segs.sound_locals.keys()):
                segments.append(segs.sound_locals[idx])

        if not segments:
            raise ValueError(f"No audio segments found in {path}")

        video_embeds, audio_embeds, mask = self._concat_segments(segments)

        return {
            "video_prompt_embeds": video_embeds.unsqueeze(0),
            "audio_prompt_embeds": audio_embeds.unsqueeze(0) if audio_embeds is not None else None,
            "prompt_attention_mask": mask.unsqueeze(0),
        }

    def get_shot_ids(self, path: Path | str) -> list[int]:
        """Get list of available shot IDs in a segmented embedding file."""
        segs = load_segmented_embeddings(path)
        return sorted(segs.shot_locals.keys())

    def get_audio_segments(self, path: Path | str) -> list[AudioSegmentInfo]:
        """
        Get list of audio segments with their timing info.

        Returns:
            List of AudioSegmentInfo objects with timing and embedding data
        """
        segs = load_segmented_embeddings(path)
        audio_segments_info = segs.metadata.get("audio_segments", [])
        result = []

        for info in audio_segments_info:
            key = info.get("key", "")
            kind = info.get("kind", "")
            start = info.get("start", 0)
            end = info.get("end", 0)
            speaker_or_source = info.get("speaker_or_source")

            # Get embeddings
            video_embeds = None
            audio_embeds = None

            if key.startswith("speech_"):
                idx = int(key.split("_")[1])
                if idx in segs.speech_locals:
                    video_embeds = segs.speech_locals[idx].get("video_embeds")
                    audio_embeds = segs.speech_locals[idx].get("audio_embeds")
            elif key.startswith("sound_"):
                idx = int(key.split("_")[1])
                if idx in segs.sound_locals:
                    video_embeds = segs.sound_locals[idx].get("video_embeds")
                    audio_embeds = segs.sound_locals[idx].get("audio_embeds")

            result.append(AudioSegmentInfo(
                key=key,
                kind=kind,
                start=start,
                end=end,
                speaker_or_source=speaker_or_source,
                video_embeds=video_embeds,
                audio_embeds=audio_embeds,
            ))

        return result

    def get_audio_segment_at_time(self, path: Path | str, time: float) -> AudioSegmentInfo | None:
        """Get the audio segment active at a specific time."""
        segments = self.get_audio_segments(path)
        for seg in segments:
            if seg.start <= time < seg.end:
                return seg
        return None

    def get_metadata(self, path: Path | str) -> dict:
        """Get metadata from a segmented embedding file."""
        segs = load_segmented_embeddings(path)
        return segs.metadata

    def load_all_shots_with_boundaries(
        self,
        path: Path | str,
        include_speech: bool = False,
        include_sound: bool = False,
    ) -> dict:
        """
        Load concatenated embeddings for ALL shots together, and return the token
        position boundaries of each segment so callers can build per-shot cross-
        attention masks.

        Segment order (same as load_for_shot, extended to all shots):
            [PAD ...] [vision_global] [shot_1_local] [shot_2_local] ... [shot_N_local]

        Because _concat_segments pads on the LEFT, every real token position is
        ``pad_len + offset_into_content``.  After left-truncation the positions
        are adjusted accordingly.

        Args:
            path:           Path to .segmented.pt file.
            include_speech: Prepend speech_global after vision_global (if present).
            include_sound:  Prepend sound_global  after speech_global (if present).

        Returns:
            {
                "video_prompt_embeds":  Tensor [max_length, D_video],
                "audio_prompt_embeds":  Tensor [max_length, D_audio] | None,
                "prompt_attention_mask": Tensor [max_length] int64,
                "text_boundaries": {
                    "global":  (start: int, end: int),   # global-caption token range
                    "shots":   [(start, end), ...],       # per-shot local token ranges
                                                          # in the same order as shot_ids
                },
                "shot_ids": list[int],  # shot IDs in the order used for "shots"
            }
        """
        segs = load_segmented_embeddings(path)

        # ── Build ordered segment list, tracking per-segment raw lengths ──────
        ordered_segments: list[dict] = []
        # (label, segment_dict) tuples for boundary bookkeeping
        segment_labels: list[str] = []   # "vision_global" | "speech_global" | "sound_global" | "shot_<id>"

        if segs.vision_global is not None:
            ordered_segments.append(segs.vision_global)
            segment_labels.append("vision_global")
        if include_speech and segs.speech_global is not None:
            ordered_segments.append(segs.speech_global)
            segment_labels.append("speech_global")
        if include_sound and segs.sound_global is not None:
            ordered_segments.append(segs.sound_global)
            segment_labels.append("sound_global")

        shot_ids_ordered = sorted(segs.shot_locals.keys())
        for shot_id in shot_ids_ordered:
            ordered_segments.append(segs.shot_locals[shot_id])
            segment_labels.append(f"shot_{shot_id}")

        # Add audio locals (speech/sound) in metadata order
        audio_segment_infos = segs.metadata.get("audio_segments", [])
        for audio_idx, info in enumerate(audio_segment_infos):
            key = info.get("key", "")
            if key.startswith("speech_"):
                idx = int(key.split("_")[1])
                if idx in segs.speech_locals:
                    ordered_segments.append(segs.speech_locals[idx])
                    segment_labels.append(f"audio_{audio_idx}")
            elif key.startswith("sound_"):
                idx = int(key.split("_")[1])
                if idx in segs.sound_locals:
                    ordered_segments.append(segs.sound_locals[idx])
                    segment_labels.append(f"audio_{audio_idx}")

        if not ordered_segments:
            raise ValueError(f"No segments found in {path}")

        # ── Compute individual segment lengths (before padding / truncation) ──
        seg_lengths: list[int] = []
        for seg in ordered_segments:
            v = seg.get("video_embeds")
            seg_lengths.append(v.shape[0] if v is not None else 0)

        total_content = sum(seg_lengths)

        # ── Concatenate with _concat_segments (handles padding & truncation) ──
        video_embeds, audio_embeds, mask = self._concat_segments(ordered_segments)

        # ── Derive token boundaries in CONTENT SPACE ──────────────────────────
        #
        # Embeddings1DConnector._replace_padded_with_learnable_registers moves
        # content to LEFT-ALIGNED positions after Block 3.  Padding is replaced
        # with learnable registers at the tail.  Therefore, the correct boundary
        # for cross-attention masking is in CONTENT SPACE (0 = first real token),
        # NOT in the padded-sequence space.
        #
        #   Padding case  (total <= max_length):
        #     After concat: [PAD...][seg0][seg1][seg2]
        #     After connector: [seg0][seg1][seg2][reg...]
        #     → use raw cursor positions (no padding offset)
        #
        #   Truncation case  (total > max_length):
        #     After concat keeps the LAST max_length tokens.
        #     Connector is a no-op (all positions valid).
        #     → shift by trunc_drop = total - max_length
        #       boundary = max(0, raw_pos - trunc_drop)
        #
        trunc_drop = max(0, total_content - self.max_length)

        global_start: int | None = None
        global_end: int   | None = None
        vision_global_range = (0, 0)
        speech_global_range = (0, 0)
        sound_global_range = (0, 0)
        shot_ranges: list[tuple[int, int]] = []
        audio_ranges: list[tuple[int, int]] = []

        cursor = 0  # position in content space (before trunc/pad)
        for label, length in zip(segment_labels, seg_lengths):
            raw_start = cursor
            raw_end   = cursor + length

            # Adjust for left-truncation; clamp to [0, max_length]
            adj_start = min(max(0, raw_start - trunc_drop), self.max_length)
            adj_end   = min(max(0, raw_end   - trunc_drop), self.max_length)

            if label.endswith("_global"):
                if global_start is None:
                    global_start = adj_start
                global_end = adj_end
                if label == "vision_global":
                    vision_global_range = (adj_start, adj_end)
                elif label == "speech_global":
                    speech_global_range = (adj_start, adj_end)
                elif label == "sound_global":
                    sound_global_range = (adj_start, adj_end)
            elif label.startswith("shot_"):
                shot_ranges.append((adj_start, adj_end))
            elif label.startswith("audio_"):
                audio_idx = int(label.split("_")[1])
                # Pad list to audio_idx if needed
                while len(audio_ranges) <= audio_idx:
                    audio_ranges.append((0, 0))
                audio_ranges[audio_idx] = (adj_start, adj_end)

            cursor += length

        text_boundaries = {
            "global": (global_start or 0, global_end or 0),
            "vision_global": vision_global_range,
            "speech_global": speech_global_range,
            "sound_global": sound_global_range,
            "shots":  shot_ranges,
            "audio":  audio_ranges,
        }

        # Number of real (non-register) tokens in the final sequence.
        # After Embeddings1DConnector, content occupies [0 : text_total_valid]
        # and learnable registers fill [text_total_valid : max_length].
        text_total_valid = min(total_content, self.max_length)

        return {
            "video_prompt_embeds":   video_embeds.unsqueeze(0),
            "audio_prompt_embeds":   audio_embeds.unsqueeze(0) if audio_embeds is not None else None,
            "prompt_attention_mask": mask.unsqueeze(0),
            "text_boundaries":       text_boundaries,
            "text_total_valid":      text_total_valid,
            "shot_ids":              shot_ids_ordered,
        }


# =============================================================================
# Convenience functions for backward compatibility
# =============================================================================

def load_as_legacy_format(
    path: Path | str,
    shot_id: int = 1,
    max_length: int = 1024,
    device: str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """
    Load segmented embeddings in the legacy format (compatible with old dataloaders).

    This function provides backward compatibility with code expecting the old format:
    {
        "video_prompt_embeds": [1, max_length, D],
        "audio_prompt_embeds": [1, max_length, D_audio] or None,
        "prompt_attention_mask": [1, max_length],
    }

    Args:
        path: Path to .segmented.pt file
        shot_id: Default shot to load
        max_length: Maximum sequence length
        device: Target device
        dtype: Target dtype

    Returns:
        Embeddings in legacy format
    """
    loader = SegmentedEmbeddingLoader(max_length=max_length, device=device, dtype=dtype)
    return loader.load_for_shot(path, shot_id=shot_id)
