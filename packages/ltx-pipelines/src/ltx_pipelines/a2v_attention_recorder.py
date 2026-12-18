# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import torch

from ltx_core.guidance.perturbations import BatchedPerturbationConfig
from ltx_core.model.transformer.attention import apply_query_temperature
from ltx_core.model.transformer.modality import Modality
from ltx_core.model.transformer.rope import apply_rotary_emb


def position_centers(positions: torch.Tensor) -> torch.Tensor:
    """Return coordinate centers as ``(B, dimensions, tokens)``."""
    if positions.ndim == 4 and positions.shape[-1] == 2:
        positions = positions.float().mean(dim=-1)
    elif positions.ndim == 3:
        positions = positions.float()
    else:
        raise ValueError(f"Unsupported position shape: {tuple(positions.shape)}")
    return positions


class A2VAttentionRecorder:
    """Inference-only recorder for reduced audio-to-video attention maps.

    The production attention backend returns only its value output. For selected
    blocks and denoising steps this recorder recomputes the same normalized,
    RoPE-applied Q/K scores in query chunks, immediately reduces them, and never
    changes the production forward output.
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        selected_blocks: list[int],
        selected_steps: list[int],
        audio_window_seconds: float = 0.20,
        expected_duration_seconds: float | None = None,
        query_chunk_size: int = 256,
    ) -> None:
        if not selected_blocks:
            raise ValueError("selected_blocks must not be empty")
        if not selected_steps:
            raise ValueError("selected_steps must not be empty")
        if audio_window_seconds <= 0:
            raise ValueError("audio_window_seconds must be positive")
        if expected_duration_seconds is not None and expected_duration_seconds <= 0:
            raise ValueError("expected_duration_seconds must be positive")
        if query_chunk_size <= 0:
            raise ValueError("query_chunk_size must be positive")

        self.output_dir = Path(output_dir)
        self.selected_blocks = sorted(set(selected_blocks))
        self.selected_steps = sorted(set(selected_steps))
        self.audio_window_seconds = float(audio_window_seconds)
        self.expected_duration_seconds = expected_duration_seconds
        self.query_chunk_size = int(query_chunk_size)

        self._handles: list[Any] = []
        self._capture_active = False
        self._current_step = -1
        self._call_in_step = -1
        self._last_sigma: float | None = None
        self._video_positions: torch.Tensor | None = None
        self._audio_positions: torch.Tensor | None = None
        self._captures: dict[str, np.ndarray] = {}
        self._capture_records: list[dict[str, Any]] = []
        self._prior_records: dict[int, dict[str, float]] = {}

    def attach(self, transformer: torch.nn.Module) -> None:
        if self._handles:
            raise RuntimeError("A2VAttentionRecorder is already attached")
        attention_model = getattr(transformer, "velocity_model", transformer)
        blocks = getattr(attention_model, "transformer_blocks", None)
        if blocks is None:
            raise ValueError("Transformer or its velocity_model does not expose transformer_blocks")
        invalid = [idx for idx in self.selected_blocks if idx < 0 or idx >= len(blocks)]
        if invalid:
            raise ValueError(f"Capture block indices out of range: {invalid}; block_count={len(blocks)}")

        for block_idx in self.selected_blocks:
            module = blocks[block_idx].audio_to_video_attn
            handle = module.register_forward_pre_hook(
                self._make_pre_hook(block_idx),
                with_kwargs=True,
            )
            self._handles.append(handle)

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def begin_transformer_call(
        self,
        video: Modality | None,
        audio: Modality | None,
        perturbations: BatchedPerturbationConfig | None,
    ) -> None:
        """Track positive/negative/STG calls and arm only the positive pass."""
        del perturbations  # Call order, not perturbation contents, identifies the positive pass.
        sigma_tensor = video.sigma if video is not None else audio.sigma
        sigma = float(sigma_tensor.detach().flatten()[0].float().cpu().item())
        if self._last_sigma is None or sigma != self._last_sigma:
            self._current_step += 1
            self._call_in_step = 0
            self._last_sigma = sigma
        else:
            self._call_in_step += 1

        is_positive_pass = self._call_in_step == 0
        if is_positive_pass and self._video_positions is None:
            if video is None or audio is None:
                raise ValueError("A2V capture requires both video and audio modalities")
            video_positions = position_centers(video.positions)
            audio_positions = position_centers(audio.positions)
            if video_positions.shape[0] != 1 or audio_positions.shape[0] != 1:
                raise ValueError(
                    "A2V visualization currently requires batch size 1: "
                    f"video={tuple(video_positions.shape)} audio={tuple(audio_positions.shape)}"
                )
            self._validate_time_coverage(video_positions, audio_positions)
            self._video_positions = video_positions
            self._audio_positions = audio_positions

        self._capture_active = is_positive_pass and self._current_step in self.selected_steps
        if self._capture_active and (self._video_positions is None or self._audio_positions is None):
            raise RuntimeError("A2V recorder was armed without validated modality positions")

    def _validate_time_coverage(
        self,
        video_positions: torch.Tensor,
        audio_positions: torch.Tensor,
    ) -> None:
        if self.expected_duration_seconds is None:
            return
        expected = float(self.expected_duration_seconds)
        tolerance = max(0.25, expected * 0.10)
        required_max = expected - tolerance
        video_max = float(video_positions[0, 0].max().item())
        audio_max = float(audio_positions[0, 0].max().item())
        if video_max < required_max or audio_max < required_max:
            raise ValueError(
                "A2V position time ranges do not cover the expected clip duration; "
                "positions must already be in seconds and must not be divided by fps again: "
                f"expected={expected:.6f}s tolerance={tolerance:.6f}s "
                f"video_max={video_max:.6f}s audio_max={audio_max:.6f}s"
            )

    def _make_pre_hook(
        self, block_idx: int
    ) -> Callable[[torch.nn.Module, tuple[Any, ...], dict[str, Any]], None]:
        def hook(module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if not self._capture_active:
                return
            if self._video_positions is None or self._audio_positions is None:
                raise RuntimeError("Recorder was armed without modality positions")

            x = args[0] if args else kwargs["x"]
            context = kwargs.get("context")
            if context is None:
                raise ValueError("A2V capture expected audio context")
            mask = kwargs.get("mask")
            pe = kwargs.get("pe")
            k_pe = kwargs.get("k_pe")
            query_temperature = kwargs.get("query_temperature")

            q = module.q_norm(module.to_q(x))
            k = module.k_norm(module.to_k(context))
            if pe is not None:
                q = apply_rotary_emb(q, pe, module.rope_type)
                k = apply_rotary_emb(k, pe if k_pe is None else k_pe, module.rope_type)
            q = apply_query_temperature(q, query_temperature)

            aligned, audio_distribution = self._reduce_attention(
                q=q,
                k=k,
                mask=mask,
                heads=module.heads,
                dim_head=module.dim_head,
                video_positions=self._video_positions,
                audio_positions=self._audio_positions,
            )
            suffix = f"s{self._current_step:02d}_b{block_idx:02d}"
            aligned_key = f"aligned_{suffix}"
            audio_key = f"audio_distribution_{suffix}"
            if aligned_key in self._captures:
                raise RuntimeError(f"Duplicate A2V capture: {aligned_key}")
            self._captures[aligned_key] = aligned.numpy().astype(np.float16)
            self._captures[audio_key] = audio_distribution.numpy().astype(np.float16)
            self._capture_records.append(
                {
                    "step": self._current_step,
                    "block": block_idx,
                    "aligned_key": aligned_key,
                    "audio_distribution_key": audio_key,
                }
            )

        return hook

    @torch.no_grad()
    def _reduce_attention(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        mask: torch.Tensor | None,
        heads: int,
        dim_head: int,
        video_positions: torch.Tensor,
        audio_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, video_tokens, inner_dim = q.shape
        if batch != 1:
            raise ValueError(f"Expected batch size 1, got {batch}")
        if inner_dim != heads * dim_head:
            raise ValueError(f"Q inner dim {inner_dim} != heads*dim_head {heads * dim_head}")
        audio_tokens = k.shape[1]
        if video_positions.shape[-1] != video_tokens or audio_positions.shape[-1] != audio_tokens:
            raise ValueError(
                "Position/token mismatch: "
                f"video_positions={tuple(video_positions.shape)} q={tuple(q.shape)} "
                f"audio_positions={tuple(audio_positions.shape)} k={tuple(k.shape)}"
            )

        q = q.view(batch, video_tokens, heads, dim_head).transpose(1, 2)
        k = k.view(batch, audio_tokens, heads, dim_head).transpose(1, 2).float()
        video_time = video_positions[0, 0].to(device=q.device, dtype=torch.float32)
        audio_time = audio_positions[0, 0].to(device=q.device, dtype=torch.float32)
        unique_video_time, video_time_index = torch.unique(video_time, sorted=True, return_inverse=True)

        aligned = torch.empty(heads, video_tokens, dtype=torch.float32, device=q.device)
        temporal_sum = torch.zeros(
            heads,
            unique_video_time.numel(),
            audio_tokens,
            dtype=torch.float32,
            device=q.device,
        )
        temporal_count = torch.zeros(unique_video_time.numel(), dtype=torch.float32, device=q.device)
        scale = 1.0 / math.sqrt(dim_head)

        for start in range(0, video_tokens, self.query_chunk_size):
            end = min(video_tokens, start + self.query_chunk_size)
            scores = torch.matmul(q[:, :, start:end].float(), k.transpose(-1, -2)) * scale
            scores = self._apply_mask(scores, mask, start, end)
            probabilities = torch.softmax(scores, dim=-1)[0]

            local_window = (
                torch.abs(video_time[start:end, None] - audio_time[None, :])
                <= self.audio_window_seconds
            )
            aligned[:, start:end] = (
                probabilities * local_window.unsqueeze(0).to(probabilities.dtype)
            ).sum(dim=-1)

            chunk_time_index = video_time_index[start:end]
            for time_idx in torch.unique(chunk_time_index).tolist():
                query_mask = chunk_time_index == time_idx
                temporal_sum[:, time_idx] += probabilities[:, query_mask].sum(dim=1)
                temporal_count[time_idx] += query_mask.sum()

            del scores, probabilities, local_window

        audio_distribution = temporal_sum / temporal_count.clamp_min(1).view(1, -1, 1)
        return aligned.cpu(), audio_distribution.cpu()

    @staticmethod
    def _apply_mask(scores: torch.Tensor, mask: torch.Tensor | None, start: int, end: int) -> torch.Tensor:
        if mask is None:
            return scores
        prepared = mask
        if prepared.ndim == 2:
            prepared = prepared.unsqueeze(0).unsqueeze(0)
        elif prepared.ndim == 3:
            prepared = prepared.unsqueeze(1)
        prepared = prepared[..., start:end, :]
        if prepared.dtype == torch.bool:
            return scores.masked_fill(~prepared, torch.finfo(scores.dtype).min)
        return scores + prepared.to(device=scores.device, dtype=scores.dtype)

    def spatial_contrast_prior(
        self,
        step: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        power: float = 1.0,
    ) -> torch.Tensor:
        """Return the current positive-pass A2V spatial contrast as ``(1,N,1)``.

        The prior averages the aligned-time attention mass over every captured
        head and selected block for ``step``. It then applies the same per-video-
        time 5th/95th percentile normalization used by the visualization code.
        The returned tensor is detached by construction because captures are
        stored as CPU NumPy arrays.
        """
        if not math.isfinite(power) or power <= 0:
            raise ValueError("Spatial-prior power must be finite and positive")
        if self._video_positions is None:
            raise RuntimeError("A2V positions are unavailable for spatial prior")
        records = [record for record in self._capture_records if record["step"] == step]
        if len(records) != len(self.selected_blocks):
            raise RuntimeError(
                "Spatial prior requires one positive-pass capture per selected block: "
                f"step={step} captures={len(records)} blocks={self.selected_blocks}"
            )

        aligned = np.stack(
            [self._captures[record["aligned_key"]].astype(np.float32) for record in records]
        ).mean(axis=(0, 1))
        video_time = position_centers(self._video_positions)[0, 0].detach().cpu().numpy()
        if aligned.shape != video_time.shape:
            raise RuntimeError(
                f"Spatial-prior shape mismatch: aligned={aligned.shape} time={video_time.shape}"
            )

        prior = np.empty_like(aligned, dtype=np.float32)
        for time_value in np.unique(video_time):
            token_mask = video_time == time_value
            spatial = aligned[token_mask]
            low, high = np.percentile(spatial, [5.0, 95.0])
            if high <= low:
                high = float(low) + 1e-6
            prior[token_mask] = np.clip((spatial - low) / (high - low), 0.0, 1.0)
        if not math.isclose(power, 1.0):
            prior = np.power(prior, power).astype(np.float32, copy=False)

        self._prior_records[step] = {
            "min": float(prior.min()),
            "mean": float(prior.mean()),
            "max": float(prior.max()),
            "p50": float(np.percentile(prior, 50.0)),
            "p95": float(np.percentile(prior, 95.0)),
            "power": float(power),
        }
        return torch.from_numpy(prior).to(device=device, dtype=dtype).view(1, -1, 1)

    def save(self) -> tuple[Path, Path]:
        expected = len(self.selected_steps) * len(self.selected_blocks)
        if len(self._capture_records) != expected:
            raise RuntimeError(
                f"Expected {expected} A2V captures, got {len(self._capture_records)}; "
                f"steps={self.selected_steps} blocks={self.selected_blocks}"
            )
        if self._video_positions is None or self._audio_positions is None:
            raise RuntimeError("No modality positions were captured")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        video_positions = position_centers(self._video_positions).cpu().numpy().astype(np.float32)
        audio_positions = position_centers(self._audio_positions).cpu().numpy().astype(np.float32)
        arrays = dict(self._captures)
        arrays["video_positions"] = video_positions
        arrays["audio_positions"] = audio_positions

        npz_path = self.output_dir / "a2v_attention_reduced.npz"
        metadata_path = self.output_dir / "metadata.json"
        np.savez_compressed(npz_path, **arrays)
        video_time_range = [
            float(video_positions[0, 0].min()),
            float(video_positions[0, 0].max()),
        ]
        audio_time_range = [
            float(audio_positions[0, 0].min()),
            float(audio_positions[0, 0].max()),
        ]
        metadata = {
            "format_version": 2,
            "description": "Reduced raw A2V softmax attention; production forward output unchanged.",
            "selected_blocks": self.selected_blocks,
            "selected_steps": self.selected_steps,
            "audio_window_seconds": self.audio_window_seconds,
            "expected_duration_seconds": self.expected_duration_seconds,
            "video_time_units": "seconds (provided by VideoLatentTools)",
            "audio_time_units": "seconds (provided by AudioLatentTools)",
            "video_time_range_seconds": video_time_range,
            "audio_time_range_seconds": audio_time_range,
            "query_chunk_size": self.query_chunk_size,
            "captures": self._capture_records,
            "video_position_shape": list(video_positions.shape),
            "audio_position_shape": list(audio_positions.shape),
            "conditional_pass_only": True,
            "visible_speech_state": "supplied by inference; formal visualization uses all_speech",
            "online_spatial_prior": self._prior_records,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        return npz_path, metadata_path


def make_test_modality(*, sigma: float, positions: torch.Tensor, tokens: int) -> SimpleNamespace:
    """Small public helper used only by synthetic tests."""
    return SimpleNamespace(
        sigma=torch.tensor([sigma]),
        positions=positions,
        latent=torch.zeros(1, tokens, 1),
    )
