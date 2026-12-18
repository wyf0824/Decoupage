# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
from __future__ import annotations

import json

import pytest
import torch

from ltx_core.types import Audio
from ltx_pipelines.latent_artifacts import load_latent_bundle, save_latent_bundle


def test_latent_bundle_round_trip(tmp_path) -> None:
    video_latent = torch.randn(1, 4, 3, 2, 2, dtype=torch.float32)
    audio = Audio(waveform=torch.randn(2, 1600), sampling_rate=16000)
    metadata = {"prompt_sha256": "abc", "num_frames": 17, "frame_rate": 16, "seed": 42}

    manifest_path = save_latent_bundle(tmp_path, "sample_1", video_latent, audio, metadata)
    loaded_video, loaded_audio, manifest = load_latent_bundle(tmp_path, "sample_1")

    assert torch.equal(loaded_video, video_latent)
    assert torch.equal(loaded_audio.waveform, audio.waveform)
    assert loaded_audio.sampling_rate == audio.sampling_rate
    assert manifest["metadata"] == metadata
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["artifact_version"] == 1


def test_latent_bundle_rejects_unsafe_sample_id(tmp_path) -> None:
    video_latent = torch.zeros(1, 4, 3, 2, 2)
    audio = Audio(waveform=torch.zeros(1, 100), sampling_rate=16000)

    with pytest.raises(ValueError, match="Unsafe sample id"):
        save_latent_bundle(tmp_path, "../escape", video_latent, audio, {})


def test_latent_bundle_detects_corruption(tmp_path) -> None:
    video_latent = torch.zeros(1, 4, 3, 2, 2)
    audio = Audio(waveform=torch.zeros(1, 100), sampling_rate=16000)
    save_latent_bundle(tmp_path, "sample_1", video_latent, audio, {})
    latent_path = tmp_path / "latents" / "sample_1.safetensors"
    latent_path.write_bytes(latent_path.read_bytes() + b"corrupt")

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        load_latent_bundle(tmp_path, "sample_1")
