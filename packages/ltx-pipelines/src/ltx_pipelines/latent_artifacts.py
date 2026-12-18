# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
"""Durable artifacts shared by split latent-generation and VAE-decode jobs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from ltx_core.types import Audio


ARTIFACT_VERSION = 1


def _safe_sample_id(sample_id: str) -> str:
    if not sample_id or sample_id in {".", ".."} or Path(sample_id).name != sample_id:
        raise ValueError(f"Unsafe sample id: {sample_id!r}")
    return sample_id


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_save_tensor(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    save_file(
        {name: tensor.detach().cpu().contiguous() for name, tensor in tensors.items()},
        str(temporary_path),
    )
    os.replace(temporary_path, path)


def _atomic_save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def save_latent_bundle(
    root: str | Path,
    sample_id: str,
    video_latent: torch.Tensor,
    audio: Audio,
    metadata: dict[str, Any],
) -> Path:
    """Save the exact pre-VAE video latent and its already-decoded audio."""
    sample_id = _safe_sample_id(sample_id)
    if video_latent.ndim != 5 or video_latent.shape[0] != 1:
        raise ValueError(
            "video_latent must have shape [1, channels, latent_frames, height, width], "
            f"got {tuple(video_latent.shape)}"
        )
    if not isinstance(audio.waveform, torch.Tensor):
        raise TypeError("audio.waveform must be a torch.Tensor")

    root_path = Path(root)
    latent_path = root_path / "latents" / f"{sample_id}.safetensors"
    audio_path = root_path / "audio" / f"{sample_id}.safetensors"
    manifest_path = root_path / "manifests" / f"{sample_id}.json"

    _atomic_save_tensor(latent_path, {"video_latent": video_latent})
    _atomic_save_tensor(audio_path, {"audio_waveform": audio.waveform})

    manifest = {
        "artifact_version": ARTIFACT_VERSION,
        "sample_id": sample_id,
        "video_latent": {
            "path": str(latent_path.relative_to(root_path)),
            "sha256": _sha256(latent_path),
            "shape": list(video_latent.shape),
            "dtype": str(video_latent.dtype),
        },
        "audio": {
            "path": str(audio_path.relative_to(root_path)),
            "sha256": _sha256(audio_path),
            "shape": list(audio.waveform.shape),
            "dtype": str(audio.waveform.dtype),
            "sampling_rate": int(audio.sampling_rate),
        },
        "metadata": metadata,
    }
    _atomic_save_json(manifest_path, manifest)
    return manifest_path


def load_latent_bundle(
    root: str | Path,
    sample_id: str,
    *,
    verify_hashes: bool = True,
) -> tuple[torch.Tensor, Audio, dict[str, Any]]:
    """Load and validate a bundle produced by :func:`save_latent_bundle`."""
    sample_id = _safe_sample_id(sample_id)
    root_path = Path(root)
    manifest_path = root_path / "manifests" / f"{sample_id}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest.get("artifact_version") != ARTIFACT_VERSION:
        raise ValueError(
            f"Unsupported artifact version in {manifest_path}: "
            f"{manifest.get('artifact_version')!r}"
        )
    if manifest.get("sample_id") != sample_id:
        raise ValueError(
            f"Manifest sample id mismatch: expected {sample_id!r}, "
            f"got {manifest.get('sample_id')!r}"
        )

    latent_path = root_path / manifest["video_latent"]["path"]
    audio_path = root_path / manifest["audio"]["path"]
    if verify_hashes:
        for path, section in (
            (latent_path, manifest["video_latent"]),
            (audio_path, manifest["audio"]),
        ):
            actual_hash = _sha256(path)
            if actual_hash != section["sha256"]:
                raise ValueError(
                    f"SHA256 mismatch for {path}: expected {section['sha256']}, "
                    f"got {actual_hash}"
                )

    video_latent = load_file(str(latent_path), device="cpu")["video_latent"]
    audio_waveform = load_file(str(audio_path), device="cpu")["audio_waveform"]
    expected_video_shape = tuple(manifest["video_latent"]["shape"])
    expected_audio_shape = tuple(manifest["audio"]["shape"])
    if tuple(video_latent.shape) != expected_video_shape:
        raise ValueError(
            f"Video latent shape mismatch for {sample_id}: "
            f"expected {expected_video_shape}, got {tuple(video_latent.shape)}"
        )
    if tuple(audio_waveform.shape) != expected_audio_shape:
        raise ValueError(
            f"Audio waveform shape mismatch for {sample_id}: "
            f"expected {expected_audio_shape}, got {tuple(audio_waveform.shape)}"
        )

    audio = Audio(
        waveform=audio_waveform,
        sampling_rate=int(manifest["audio"]["sampling_rate"]),
    )
    return video_latent, audio, manifest
