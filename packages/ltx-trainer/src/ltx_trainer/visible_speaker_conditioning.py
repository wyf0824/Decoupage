# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from ltx_trainer.audio_speaker_conditioning import speaker_label_to_id
from ltx_trainer.shot_attention import video_shot_boundaries
from ltx_trainer.shot_caption_parser import parse_prompt


_SAMPLE_ID_KEYS = (
    "sample_id",
    "row_id",
    "video_id",
    "media_path",
    "video_path",
    "sample_pt",
    "path",
    "id",
)
_RECORD_CONTAINER_KEYS = ("records", "results", "data", "items", "samples")
_SHOT_CONTAINER_KEYS = ("shots", "shot_results", "shot_visible_roles", "shot_roles")
_VISIBLE_ROLE_KEYS = (
    "visible_roles",
    "visible_characters",
    "visible_character",
    "visible_character_ids",
)
VISIBLE_ROLE_CHANNELS = 4


def visible_role_records_from_prompt(
    prompt: str,
    max_speakers: int = VISIBLE_ROLE_CHANNELS,
) -> list[dict[str, Any]]:
    """Infer each shot's visible role set from its visual-caption character tags.

    Only tags before the optional ``Speaker state:`` suffix are visual evidence.
    This intentionally avoids leaking the active-speaker annotation into the
    visible-role set for off-screen speech.
    """
    records: list[dict[str, Any]] = []
    for shot in parse_prompt(prompt).vision_shots:
        visual_caption = re.split(
            r"Speaker state:",
            shot.local_caption,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        role_ids = {
            int(match.group(1))
            for match in re.finditer(
                r"\[character\s*(\d+)\]",
                visual_caption,
                flags=re.IGNORECASE,
            )
            if 1 <= int(match.group(1)) <= max_speakers
        }
        records.append(
            {"shot_id": shot.shot_id, "visible_roles": sorted(role_ids)}
        )
    return records


def apply_visible_role_intervention(
    visible_role_mask: torch.Tensor,
    intervention: str,
) -> torch.Tensor:
    """Apply a causal visible-role ablation without changing audio speaker ids."""
    if intervention == "normal":
        return visible_role_mask
    if intervention == "zero":
        return torch.zeros_like(visible_role_mask)
    if intervention == "cyclic_swap":
        return torch.roll(visible_role_mask, shifts=1, dims=-1)
    raise ValueError(f"Unknown video visible-role intervention: {intervention}")


def sample_key_variants(value: str | Path) -> set[str]:
    """Return path/basename/stem aliases used to join sidecar rows to latent files."""
    raw = str(value).strip()
    if not raw:
        return set()
    path = Path(raw)
    variants = {raw.strip("/"), path.as_posix().strip("/"), path.name, path.stem}
    if path.suffix:
        variants.add(path.with_suffix(".pt").as_posix().strip("/"))
        variants.add(path.with_suffix(".pt").name)
    parts = path.parts
    for idx in range(len(parts)):
        variants.add(Path(*parts[idx:]).as_posix().strip("/"))
    return {variant for variant in variants if variant}


def _sample_id(row: Mapping[str, Any]) -> str | None:
    for key in _SAMPLE_ID_KEYS:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return None


def _shot_id(value: Any) -> int | None:
    if isinstance(value, int):
        return value if value > 0 else None
    match = re.search(r"\d+", str(value))
    if match is None:
        return None
    result = int(match.group())
    return result if result > 0 else None


def _visible_role_ids(value: Any, max_speakers: int) -> frozenset[int]:
    if value is None:
        return frozenset()
    if isinstance(value, Mapping):
        value = value.get("role", value.get("character", value.get("id")))
    if isinstance(value, int):
        values: Sequence[Any] = [value]
    elif isinstance(value, str):
        labels = re.findall(r"character\s*\d+", value, flags=re.IGNORECASE)
        values = labels if labels else [part.strip() for part in value.split(",")]
    elif isinstance(value, Sequence):
        values = value
    else:
        values = [value]

    role_ids: set[int] = set()
    for item in values:
        if isinstance(item, Mapping):
            item = item.get("role", item.get("character", item.get("id")))
        if isinstance(item, int):
            role_id = item
        else:
            label = str(item).replace(" ", "")
            role_id = speaker_label_to_id(label, max_speakers=max_speakers)
        if 1 <= role_id <= max_speakers:
            role_ids.add(role_id)
    return frozenset(role_ids)


def _top_level_records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if not isinstance(payload, dict):
        raise ValueError("Visible-role sidecar must contain a JSON object or array")

    for key in _RECORD_CONTAINER_KEYS:
        rows = payload.get(key)
        if isinstance(rows, list):
            return [row for row in rows if isinstance(row, dict)]

    records: list[dict[str, Any]] = []
    for sample_id, value in payload.items():
        if isinstance(value, dict):
            row = dict(value)
            row.setdefault("sample_id", sample_id)
            records.append(row)
        elif isinstance(value, list):
            records.append({"sample_id": sample_id, "shots": value})
    return records


def _shot_rows(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    nested = row.get("result")
    if isinstance(nested, dict):
        merged = dict(nested)
        sample_id = _sample_id(row)
        if sample_id is not None:
            merged.setdefault("sample_id", sample_id)
        row = merged

    for key in _SHOT_CONTAINER_KEYS:
        shots = row.get(key)
        if isinstance(shots, list):
            return [shot for shot in shots if isinstance(shot, dict)]
        if isinstance(shots, dict):
            result: list[dict[str, Any]] = []
            for shot_id, value in shots.items():
                if isinstance(value, dict):
                    shot = dict(value)
                    shot.setdefault("shot_id", shot_id)
                else:
                    shot = {"shot_id": shot_id, "visible_roles": value}
                result.append(shot)
            return result
    return [dict(row)] if "shot_id" in row else []


def load_visible_role_index(
    metadata_path: str | Path,
    max_speakers: int = 8,
) -> dict[str, dict[int, frozenset[int]]]:
    """Load shot-visible roles and index them by common sample-path aliases.

    Supported normalized content is either flat
    ``{sample_id, shot_id, visible_roles}`` records or per-sample records with a
    ``shots`` list. A top-level list, a conventional records/results/data/items
    container, and a mapping keyed by sample id are accepted.
    """
    path = Path(metadata_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Visible-role metadata does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))

    index: dict[str, dict[int, frozenset[int]]] = {}
    valid_shots = 0
    for row in _top_level_records(payload):
        sample_id = _sample_id(row)
        nested = row.get("result")
        if sample_id is None and isinstance(nested, dict):
            sample_id = _sample_id(nested)
        if sample_id is None:
            continue

        parsed_shots: dict[int, frozenset[int]] = {}
        for shot in _shot_rows(row):
            sid = _shot_id(shot.get("shot_id"))
            if sid is None:
                continue
            role_value = next((shot[key] for key in _VISIBLE_ROLE_KEYS if key in shot), None)
            parsed_shots[sid] = _visible_role_ids(role_value, max_speakers=max_speakers)
            valid_shots += 1
        if not parsed_shots:
            continue

        for key in sample_key_variants(sample_id):
            index.setdefault(key, {}).update(parsed_shots)

    if not index:
        raise ValueError(
            f"No usable (sample_id, shot_id, visible role) records found in {path}"
        )
    if valid_shots == 0:
        raise ValueError(f"No valid shot records found in {path}")
    return index


def resolve_visible_roles(
    index: Mapping[str, dict[int, frozenset[int]]],
    sample_path: str | Path,
) -> dict[int, frozenset[int]] | None:
    for key in sample_key_variants(sample_path):
        roles = index.get(key)
        if roles is not None:
            return roles
    return None


def build_visible_role_mask(
    *,
    batch_visible_roles: Sequence[Sequence[dict[str, Any]]],
    batch_shot_ids: Sequence[Sequence[int]],
    batch_shot_cut_frames: Sequence[Sequence[int]],
    num_latent_frames: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    max_speakers: int = VISIBLE_ROLE_CHANNELS,
) -> torch.Tensor:
    """Build a per-video-token multi-hot set of characters visible in each shot."""
    batch_size = len(batch_visible_roles)
    if not (len(batch_shot_ids) == len(batch_shot_cut_frames) == batch_size):
        raise ValueError("Visible-role metadata batch size does not match video batch size")

    video_seq_len = num_latent_frames * height * width
    visible_role_mask = torch.zeros(
        batch_size,
        video_seq_len,
        max_speakers,
        dtype=dtype,
        device=device,
    )

    for batch_idx in range(batch_size):
        shot_ids = [int(value) for value in batch_shot_ids[batch_idx]]
        cuts = [int(value) for value in batch_shot_cut_frames[batch_idx]]
        bounds = video_shot_boundaries(cuts, num_latent_frames, height, width)
        if len(shot_ids) != len(bounds):
            raise ValueError(
                "shot_ids must align with shot_cut_frames: "
                f"got {len(shot_ids)} ids for {len(bounds)} shot intervals"
            )

        roles_by_shot: dict[int, frozenset[int]] = {}
        for shot in batch_visible_roles[batch_idx]:
            shot_id = _shot_id(shot.get("shot_id"))
            if shot_id is None:
                continue
            roles_by_shot[shot_id] = _visible_role_ids(
                shot.get("visible_roles"),
                max_speakers=max_speakers,
            )
        missing = [shot_id for shot_id in shot_ids if shot_id not in roles_by_shot]
        if missing:
            raise ValueError(f"Missing visible-role labels for shot ids {missing}")

        for shot_id, (start_token, end_token) in zip(shot_ids, bounds, strict=True):
            for role_id in roles_by_shot[shot_id]:
                visible_role_mask[batch_idx, start_token:end_token, role_id - 1] = 1

    return visible_role_mask


def build_active_visible_speaker_conditioning(
    *,
    batch_audio_segments: Sequence[Sequence[dict[str, Any]]],
    batch_visible_roles: Sequence[Sequence[dict[str, Any]]],
    batch_shot_ids: Sequence[Sequence[int]],
    batch_shot_cut_frames: Sequence[Sequence[int]],
    video_positions: torch.Tensor,
    num_latent_frames: int,
    height: int,
    width: int,
    max_speakers: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the per-video-token visible speaker id and A2V residual gate.

    The role id is the intersection between the active speech speaker and the
    current shot's visible-role set. The A2V gate stays open for silence and
    visible speech, and closes only for active off-screen speech.
    """
    batch_size, _, video_seq_len, _ = video_positions.shape
    if not (
        len(batch_audio_segments)
        == len(batch_visible_roles)
        == len(batch_shot_ids)
        == len(batch_shot_cut_frames)
        == batch_size
    ):
        raise ValueError("Visible-speaker metadata batch size does not match video batch size")

    visible_speaker_ids = torch.zeros(
        batch_size,
        video_seq_len,
        dtype=torch.long,
        device=video_positions.device,
    )
    a2v_gate = torch.ones(
        batch_size,
        video_seq_len,
        dtype=video_positions.dtype,
        device=video_positions.device,
    )

    for batch_idx in range(batch_size):
        shot_ids = [int(value) for value in batch_shot_ids[batch_idx]]
        cuts = [int(value) for value in batch_shot_cut_frames[batch_idx]]
        bounds = video_shot_boundaries(cuts, num_latent_frames, height, width)
        if len(shot_ids) != len(bounds):
            raise ValueError(
                "shot_ids must align with shot_cut_frames: "
                f"got {len(shot_ids)} ids for {len(bounds)} shot intervals"
            )

        roles_by_shot: dict[int, frozenset[int]] = {}
        for shot in batch_visible_roles[batch_idx]:
            sid = _shot_id(shot.get("shot_id"))
            if sid is None:
                continue
            roles_by_shot[sid] = _visible_role_ids(
                shot.get("visible_roles"),
                max_speakers=max_speakers,
            )
        missing = [shot_id for shot_id in shot_ids if shot_id not in roles_by_shot]
        if missing:
            raise ValueError(f"Missing visible-role labels for shot ids {missing}")

        token_starts = video_positions[batch_idx, 0, :, 0]
        token_ends = video_positions[batch_idx, 0, :, 1]
        token_durations = (token_ends - token_starts).clamp_min(
            torch.finfo(video_positions.dtype).eps
        )
        active_speaker = torch.zeros(video_seq_len, dtype=torch.long, device=video_positions.device)
        for segment in batch_audio_segments[batch_idx]:
            if str(segment.get("kind", "speech")).lower() != "speech":
                continue
            role_id = speaker_label_to_id(
                str(segment.get("speaker_or_source", "")),
                max_speakers=max_speakers,
            )
            if role_id == 0:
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
            active_speaker[overlap / token_durations >= 0.5] = role_id

        for shot_id, (start_token, end_token) in zip(shot_ids, bounds, strict=True):
            active = active_speaker[start_token:end_token]
            role_is_visible = torch.zeros_like(active, dtype=torch.bool)
            for role_id in roles_by_shot[shot_id]:
                role_is_visible |= active == role_id
            has_speech = active > 0
            visible_speaker_ids[batch_idx, start_token:end_token] = torch.where(
                role_is_visible,
                active,
                torch.zeros_like(active),
            )
            a2v_gate[batch_idx, start_token:end_token] = (~has_speech | role_is_visible).to(
                dtype=video_positions.dtype
            )

    return visible_speaker_ids, a2v_gate


def visible_speech_state_from_ids(
    visible_speaker_ids: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Map matched visible-speaker ids to the strict binary semantic state.

    Zero is an active quiet/offscreen/silence condition. Any matched visible
    speaker id maps to one. This intentionally differs from the legacy A2V
    gate, which kept silence open.
    """
    if visible_speaker_ids.ndim != 2:
        raise ValueError(
            "visible_speaker_ids must have shape (B, T), "
            f"got {tuple(visible_speaker_ids.shape)}"
        )
    state_dtype = dtype or torch.float32
    return visible_speaker_ids.ne(0).to(dtype=state_dtype)
