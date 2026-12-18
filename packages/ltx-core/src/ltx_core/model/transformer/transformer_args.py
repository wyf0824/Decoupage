# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from ltx_core.model.transformer.adaln import AdaLayerNormSingle
from ltx_core.model.transformer.modality import Modality
from ltx_core.model.transformer.rope import (
    LTXRopeType,
    generate_freq_grid_np,
    generate_freq_grid_pytorch,
    precompute_freqs_cis,
)


@dataclass(frozen=True)
class TransformerArgs:
    x: torch.Tensor
    context: torch.Tensor
    context_mask: torch.Tensor
    timesteps: torch.Tensor
    embedded_timestep: torch.Tensor
    positional_embeddings: torch.Tensor
    cross_positional_embeddings: torch.Tensor | None
    cross_scale_shift_timestep: torch.Tensor | None
    cross_gate_timestep: torch.Tensor | None
    enabled: bool
    cross_time_positions: torch.Tensor | None = None
    prompt_timestep: torch.Tensor | None = None
    self_attention_mask: torch.Tensor | None = (
        None  # Additive log-space self-attention bias (B, 1, T, T), None = full attention
    )
    av_cross_mask: torch.Tensor | None = None  # (B, 1, T_video, T_audio), stored on audio TransformerArgs
    speaker_ids: torch.Tensor | None = None  # (B, T_audio), active speaker ids, stored on audio TransformerArgs
    visible_speaker_ids: torch.Tensor | None = None  # (B, T_video), active visible speaker ids on video
    visible_role_mask: torch.Tensor | None = None  # (B, T_video, N_roles), visible-character multi-hot on video
    a2v_residual_gate: torch.Tensor | None = None  # (B, T_video), zero only for active off-screen speech
    a2v_query_temperature: torch.Tensor | None = None  # (B, T_video), positive A2V softmax temperature
    a2v_temporal_null_mask: torch.Tensor | None = None  # (B, T_video), True selects mean projected A2V values
    visible_speech_state: torch.Tensor | None = None  # (B, T_video), 1=visible speech, 0=quiet/offscreen
    a2v_null_route_gate: torch.Tensor | None = None  # (B, T_video), 1=active off-screen speech only
    ref_audio_adaln: torch.Tensor | None = None  # (B, T_audio, 3 * D_audio), stored on audio TransformerArgs
    ref_audio_tokens: torch.Tensor | None = None  # (B, T_audio, L_ref, D_ref), selected active-speaker ref memory
    ref_audio_token_mask: torch.Tensor | None = None  # (B, T_audio, L_ref), True = valid ref memory token
    ref_audio_prepend_tokens: torch.Tensor | None = None  # (B, T_ref, D_audio), projected ref mel prefix tokens
    ref_audio_prepend_mask: torch.Tensor | None = None  # (B, T_ref) or (B, T_audio, T_ref), True = valid ref mel prefix token
    ref_audio_prepend_positional_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None
    ref_audio_concat_len: int = 0


class TransformerArgsPreprocessor:
    def __init__(  # noqa: PLR0913
        self,
        patchify_proj: torch.nn.Linear,
        adaln: AdaLayerNormSingle,
        inner_dim: int,
        max_pos: list[int],
        num_attention_heads: int,
        use_middle_indices_grid: bool,
        timestep_scale_multiplier: int,
        double_precision_rope: bool,
        positional_embedding_theta: float,
        rope_type: LTXRopeType,
        caption_projection: torch.nn.Module | None = None,
        prompt_adaln: AdaLayerNormSingle | None = None,
    ) -> None:
        self.patchify_proj = patchify_proj
        self.adaln = adaln
        self.inner_dim = inner_dim
        self.max_pos = max_pos
        self.num_attention_heads = num_attention_heads
        self.use_middle_indices_grid = use_middle_indices_grid
        self.timestep_scale_multiplier = timestep_scale_multiplier
        self.double_precision_rope = double_precision_rope
        self.positional_embedding_theta = positional_embedding_theta
        self.rope_type = rope_type
        self.caption_projection = caption_projection
        self.prompt_adaln = prompt_adaln

    def _prepare_timestep(
        self, timestep: torch.Tensor, adaln: AdaLayerNormSingle, batch_size: int, hidden_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare timestep embeddings."""
        timestep_scaled = timestep * self.timestep_scale_multiplier
        timestep, embedded_timestep = adaln(
            timestep_scaled.flatten(),
            hidden_dtype=hidden_dtype,
        )
        # Second dimension is 1 or number of tokens (if timestep_per_token)
        timestep = timestep.view(batch_size, -1, timestep.shape[-1])
        embedded_timestep = embedded_timestep.view(batch_size, -1, embedded_timestep.shape[-1])

        return timestep, embedded_timestep

    def _prepare_context(
        self,
        context: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Prepare context for transformer blocks."""
        if self.caption_projection is not None:
            context = self.caption_projection(context)
        batch_size = x.shape[0]
        return context.view(batch_size, -1, x.shape[-1])

    def _prepare_attention_mask(self, attention_mask: torch.Tensor | None, x_dtype: torch.dtype) -> torch.Tensor | None:
        """Prepare attention mask."""
        if attention_mask is None or torch.is_floating_point(attention_mask):
            return attention_mask

        return (attention_mask.to(x_dtype) - 1).reshape(
            (attention_mask.shape[0], 1, -1, attention_mask.shape[-1])
        ) * torch.finfo(x_dtype).max

    def _prepare_self_attention_mask(
        self, attention_mask: torch.Tensor | None, x_dtype: torch.dtype
    ) -> torch.Tensor | None:
        """Prepare self-attention weights by converting nonnegative values to additive log-space bias.
        Input shape: (B, T, T) with values >= 0.
        Output shape: (B, 1, T, T) with 0.0 for full attention and a large negative value
        for masked positions.
        Positions with attention_mask <= 0 are fully masked (mapped to the dtype's minimum
        representable value). Strictly positive entries are converted via log-space for
        smooth attenuation or amplification, with small values clamped for numerical stability.
        Returns None if input is None (no masking).
        """
        if attention_mask is None:
            return None

        # Convert nonnegative attention weights to additive log-space bias:
        #   1.0 -> log(1.0) = 0.0  (no bias, full attention)
        #   0.0 -> finfo.min        (fully masked)
        #   2.0 -> log(2.0)          (equivalent to duplicating an identical K/V)
        finfo = torch.finfo(x_dtype)
        eps = finfo.tiny

        bias = torch.full_like(attention_mask, finfo.min, dtype=x_dtype)
        positive = attention_mask > 0
        if positive.any():
            bias[positive] = torch.log(attention_mask[positive].clamp(min=eps)).to(x_dtype)

        return bias.unsqueeze(1)  # (B, 1, T, T) for head broadcast

    def _prepend_ref_text_block_mask(
        self,
        attention_mask: torch.Tensor | None,
        *,
        batch_size: int,
        ref_len: int,
        target_len: int,
        text_len: int,
        x_dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if attention_mask is None:
            target_bias = torch.zeros(batch_size, 1, target_len, text_len, dtype=x_dtype, device=device)
        else:
            target_bias = attention_mask.to(device=device, dtype=x_dtype)
            if target_bias.ndim == 2:
                target_bias = target_bias[:, None, None, :]
            elif target_bias.ndim == 3:
                target_bias = target_bias[:, None, :, :]
            if target_bias.ndim != 4:
                raise ValueError(f"context_mask must be 2D, 3D, or 4D, got {tuple(target_bias.shape)}")
            if target_bias.shape[-2] == 1:
                target_bias = target_bias.expand(-1, -1, target_len, -1)
            elif target_bias.shape[-2] != target_len:
                raise ValueError(
                    "target context mask length must match target audio length before ref concat: "
                    f"got {target_bias.shape[-2]} and expected {target_len}"
                )

        ref_bias = torch.full(
            (batch_size, target_bias.shape[1], ref_len, text_len),
            torch.finfo(x_dtype).min,
            dtype=x_dtype,
            device=device,
        )
        return torch.cat([ref_bias, target_bias], dim=-2)

    def _prepend_ref_self_attention_mask(
        self,
        self_attention_mask: torch.Tensor | None,
        *,
        batch_size: int,
        ref_len: int,
        target_len: int,
        ref_key_mask: torch.Tensor | None = None,
        target_speaker_ids: torch.Tensor | None = None,
        x_dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        if self_attention_mask is not None and self_attention_mask.shape[-2:] != (target_len, target_len):
            raise ValueError(
                "self_attention_mask must match target audio length before ref concat: "
                f"got {tuple(self_attention_mask.shape[-2:])}, expected {(target_len, target_len)}"
            )
        if ref_key_mask is not None:
            if ref_key_mask.shape != (batch_size, ref_len):
                raise ValueError(
                    "ref_audio_concat_mask must have shape (B, T_ref): "
                    f"got {tuple(ref_key_mask.shape)}, expected {(batch_size, ref_len)}"
                )
            ref_key_mask = ref_key_mask.to(device=device).bool()
        if target_speaker_ids is not None:
            if target_speaker_ids.shape != (batch_size, target_len):
                raise ValueError(
                    "speaker_ids must match target audio length before ref concat: "
                    f"got {tuple(target_speaker_ids.shape)}, expected {(batch_size, target_len)}"
                )
            target_speaker_ids = target_speaker_ids.to(device=device)
        total_len = ref_len + target_len
        head_dim = 1 if self_attention_mask is None else self_attention_mask.shape[1]
        full_mask = torch.zeros(
            batch_size,
            head_dim,
            total_len,
            total_len,
            dtype=x_dtype,
            device=device,
        )
        if self_attention_mask is not None:
            full_mask[:, :, ref_len:, ref_len:] = self_attention_mask.to(device=device, dtype=x_dtype)

        blocked = torch.full((), torch.finfo(x_dtype).min, dtype=x_dtype, device=device)
        full_mask[:, :, :ref_len, ref_len:] = blocked

        if ref_key_mask is not None:
            ref_can_read_ref = ref_key_mask[:, None, :].expand(batch_size, ref_len, ref_len)
            ref_ref_bias = torch.where(
                ref_can_read_ref[:, None, :, :],
                torch.zeros((), dtype=x_dtype, device=device),
                blocked,
            )
            full_mask[:, :, :ref_len, :ref_len] = ref_ref_bias.expand(-1, head_dim, -1, -1)

            target_can_read_ref = ref_key_mask[:, None, :].expand(batch_size, target_len, ref_len)
            if target_speaker_ids is not None:
                target_can_read_ref = target_can_read_ref & (target_speaker_ids == 1)[:, :, None]
            ref_bias = torch.where(
                target_can_read_ref[:, None, :, :],
                torch.zeros((), dtype=x_dtype, device=device),
                blocked,
            )
            full_mask[:, :, ref_len:, :ref_len] = ref_bias.expand(-1, head_dim, -1, -1)
        return full_mask

    def _concat_positional_embeddings(
        self,
        ref_pe: tuple[torch.Tensor, torch.Tensor],
        target_pe: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return tuple(
            torch.cat([ref_item, target_item], dim=-2 if ref_item.ndim == 4 else 1)
            for ref_item, target_item in zip(ref_pe, target_pe)
        )

    def _prepare_positional_embeddings(
        self,
        positions: torch.Tensor,
        inner_dim: int,
        max_pos: list[int],
        use_middle_indices_grid: bool,
        num_attention_heads: int,
        x_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Prepare positional embeddings."""
        freq_grid_generator = generate_freq_grid_np if self.double_precision_rope else generate_freq_grid_pytorch
        pe = precompute_freqs_cis(
            positions,
            dim=inner_dim,
            out_dtype=x_dtype,
            theta=self.positional_embedding_theta,
            max_pos=max_pos,
            use_middle_indices_grid=use_middle_indices_grid,
            num_attention_heads=num_attention_heads,
            rope_type=self.rope_type,
            freq_grid_generator=freq_grid_generator,
        )
        return pe

    @staticmethod
    def _resize_token_positions(positions: torch.Tensor, token_len: int) -> torch.Tensor:
        token_dim = -2 if positions.ndim == 4 else 1
        old_len = positions.shape[token_dim]
        if old_len == token_len:
            return positions

        positions_as_last = positions.movedim(token_dim, -1)
        flat = positions_as_last.reshape(-1, 1, old_len)
        resized = F.interpolate(flat.float(), size=token_len, mode="linear", align_corners=False)
        resized = resized.reshape(*positions_as_last.shape[:-1], token_len).movedim(-1, token_dim)
        return resized.to(device=positions.device, dtype=positions.dtype)

    def prepare(
        self,
        modality: Modality,
        cross_modality: Modality | None = None,  # noqa: ARG002
    ) -> TransformerArgs:
        x = self.patchify_proj(modality.latent)
        batch_size = x.shape[0]
        timestep, embedded_timestep = self._prepare_timestep(
            modality.timesteps, self.adaln, batch_size, modality.latent.dtype
        )
        prompt_timestep = None
        if self.prompt_adaln is not None:
            prompt_timestep, _ = self._prepare_timestep(
                modality.sigma, self.prompt_adaln, batch_size, modality.latent.dtype
            )
        context = self._prepare_context(modality.context, x)
        attention_mask = self._prepare_attention_mask(modality.context_mask, modality.latent.dtype)
        pe = self._prepare_positional_embeddings(
            positions=modality.positions,
            inner_dim=self.inner_dim,
            max_pos=self.max_pos,
            use_middle_indices_grid=self.use_middle_indices_grid,
            num_attention_heads=self.num_attention_heads,
            x_dtype=modality.latent.dtype,
        )
        self_attention_mask = self._prepare_self_attention_mask(modality.attention_mask, modality.latent.dtype)
        ref_audio_prepend_pe = None
        if modality.ref_audio_prepend_tokens is not None:
            ref_positions = self._resize_token_positions(
                modality.positions,
                modality.ref_audio_prepend_tokens.shape[1],
            )
            ref_positions = ref_positions - x.shape[1]
            ref_audio_prepend_pe = self._prepare_positional_embeddings(
                positions=ref_positions,
                inner_dim=self.inner_dim,
                max_pos=self.max_pos,
                use_middle_indices_grid=self.use_middle_indices_grid,
                num_attention_heads=self.num_attention_heads,
                x_dtype=modality.latent.dtype,
            )
        ref_audio_concat_len = 0
        if modality.ref_audio_concat_tokens is not None:
            ref_tokens = modality.ref_audio_concat_tokens.to(device=x.device, dtype=x.dtype)
            if ref_tokens.shape[0] != x.shape[0] or ref_tokens.shape[-1] != x.shape[-1]:
                raise ValueError(
                    "ref_audio_concat_tokens must be projected to audio hidden dim: "
                    f"got {tuple(ref_tokens.shape)} for target hidden {tuple(x.shape)}"
                )
            ref_audio_concat_len = ref_tokens.shape[1]
            target_len = x.shape[1]

            ref_timestep = torch.zeros(
                modality.timesteps.shape[0],
                ref_audio_concat_len,
                device=modality.timesteps.device,
                dtype=modality.timesteps.dtype,
            )
            ref_timestep, ref_embedded_timestep = self._prepare_timestep(
                ref_timestep,
                self.adaln,
                batch_size,
                modality.latent.dtype,
            )
            ref_positions = self._resize_token_positions(modality.positions, ref_audio_concat_len) - target_len
            ref_pe = self._prepare_positional_embeddings(
                positions=ref_positions,
                inner_dim=self.inner_dim,
                max_pos=self.max_pos,
                use_middle_indices_grid=self.use_middle_indices_grid,
                num_attention_heads=self.num_attention_heads,
                x_dtype=modality.latent.dtype,
            )
            x = torch.cat([ref_tokens, x], dim=1)
            timestep = torch.cat([ref_timestep, timestep], dim=1)
            embedded_timestep = torch.cat([ref_embedded_timestep, embedded_timestep], dim=1)
            pe = self._concat_positional_embeddings(ref_pe, pe)
            attention_mask = self._prepend_ref_text_block_mask(
                attention_mask,
                batch_size=batch_size,
                ref_len=ref_audio_concat_len,
                target_len=target_len,
                text_len=context.shape[1],
                x_dtype=modality.latent.dtype,
                device=x.device,
            )
            self_attention_mask = self._prepend_ref_self_attention_mask(
                self_attention_mask,
                batch_size=batch_size,
                ref_len=ref_audio_concat_len,
                target_len=target_len,
                ref_key_mask=modality.ref_audio_concat_mask,
                target_speaker_ids=modality.speaker_ids,
                x_dtype=modality.latent.dtype,
                device=x.device,
            )
            if modality.speaker_ids is not None:
                ref_speaker_ids = torch.zeros(
                    modality.speaker_ids.shape[0],
                    ref_audio_concat_len,
                    device=modality.speaker_ids.device,
                    dtype=modality.speaker_ids.dtype,
                )
                speaker_ids = torch.cat([ref_speaker_ids, modality.speaker_ids], dim=1)
            else:
                speaker_ids = None
        else:
            speaker_ids = modality.speaker_ids
        ref_audio_prepend_tokens = None if ref_audio_concat_len > 0 else modality.ref_audio_prepend_tokens
        ref_audio_prepend_mask = None if ref_audio_concat_len > 0 else modality.ref_audio_prepend_mask
        ref_audio_prepend_pe = None if ref_audio_concat_len > 0 else ref_audio_prepend_pe
        return TransformerArgs(
            x=x,
            context=context,
            context_mask=attention_mask,
            timesteps=timestep,
            embedded_timestep=embedded_timestep,
            positional_embeddings=pe,
            cross_positional_embeddings=None,
            cross_time_positions=None,
            cross_scale_shift_timestep=None,
            cross_gate_timestep=None,
            enabled=modality.enabled,
            prompt_timestep=prompt_timestep,
            self_attention_mask=self_attention_mask,
            av_cross_mask=modality.av_cross_mask,
            speaker_ids=speaker_ids,
            visible_speaker_ids=modality.visible_speaker_ids,
            visible_role_mask=modality.visible_role_mask,
            a2v_residual_gate=modality.a2v_residual_gate,
            a2v_query_temperature=modality.a2v_query_temperature,
            a2v_temporal_null_mask=modality.a2v_temporal_null_mask,
            visible_speech_state=modality.visible_speech_state,
            a2v_null_route_gate=modality.a2v_null_route_gate,
            ref_audio_adaln=modality.ref_audio_adaln,
            ref_audio_tokens=modality.ref_audio_tokens,
            ref_audio_token_mask=modality.ref_audio_token_mask,
            ref_audio_prepend_tokens=ref_audio_prepend_tokens,
            ref_audio_prepend_mask=ref_audio_prepend_mask,
            ref_audio_prepend_positional_embeddings=ref_audio_prepend_pe,
            ref_audio_concat_len=ref_audio_concat_len,
        )


class MultiModalTransformerArgsPreprocessor:
    def __init__(  # noqa: PLR0913
        self,
        patchify_proj: torch.nn.Linear,
        adaln: AdaLayerNormSingle,
        cross_scale_shift_adaln: AdaLayerNormSingle,
        cross_gate_adaln: AdaLayerNormSingle,
        inner_dim: int,
        max_pos: list[int],
        num_attention_heads: int,
        cross_pe_max_pos: int,
        use_middle_indices_grid: bool,
        audio_cross_attention_dim: int,
        timestep_scale_multiplier: int,
        double_precision_rope: bool,
        positional_embedding_theta: float,
        rope_type: LTXRopeType,
        av_ca_timestep_scale_multiplier: int,
        caption_projection: torch.nn.Module | None = None,
        prompt_adaln: AdaLayerNormSingle | None = None,
    ) -> None:
        self.simple_preprocessor = TransformerArgsPreprocessor(
            patchify_proj=patchify_proj,
            adaln=adaln,
            inner_dim=inner_dim,
            max_pos=max_pos,
            num_attention_heads=num_attention_heads,
            use_middle_indices_grid=use_middle_indices_grid,
            timestep_scale_multiplier=timestep_scale_multiplier,
            double_precision_rope=double_precision_rope,
            positional_embedding_theta=positional_embedding_theta,
            rope_type=rope_type,
            caption_projection=caption_projection,
            prompt_adaln=prompt_adaln,
        )
        self.cross_scale_shift_adaln = cross_scale_shift_adaln
        self.cross_gate_adaln = cross_gate_adaln
        self.cross_pe_max_pos = cross_pe_max_pos
        self.audio_cross_attention_dim = audio_cross_attention_dim
        self.av_ca_timestep_scale_multiplier = av_ca_timestep_scale_multiplier

    def prepare(
        self,
        modality: Modality,
        cross_modality: Modality | None = None,
    ) -> TransformerArgs:
        transformer_args = self.simple_preprocessor.prepare(modality)
        if cross_modality is None:
            return transformer_args

        if cross_modality.sigma.numel() > 1:
            if cross_modality.sigma.shape[0] != modality.timesteps.shape[0]:
                raise ValueError("Cross modality sigma must have the same batch size as the modality")
            if cross_modality.sigma.ndim != 1:
                raise ValueError("Cross modality sigma must be a 1D tensor")

        cross_timestep = cross_modality.sigma.view(
            modality.timesteps.shape[0], 1, *[1] * len(modality.timesteps.shape[2:])
        )

        cross_pe = self.simple_preprocessor._prepare_positional_embeddings(
            positions=modality.positions[:, 0:1, :],
            inner_dim=self.audio_cross_attention_dim,
            max_pos=[self.cross_pe_max_pos],
            use_middle_indices_grid=True,
            num_attention_heads=self.simple_preprocessor.num_attention_heads,
            x_dtype=modality.latent.dtype,
        )

        cross_scale_shift_timestep, cross_gate_timestep = self._prepare_cross_attention_timestep(
            timestep=cross_timestep,
            timestep_scale_multiplier=self.simple_preprocessor.timestep_scale_multiplier,
            batch_size=transformer_args.x.shape[0],
            hidden_dtype=modality.latent.dtype,
        )

        return replace(
            transformer_args,
            cross_positional_embeddings=cross_pe,
            cross_time_positions=modality.positions[:, 0],
            cross_scale_shift_timestep=cross_scale_shift_timestep,
            cross_gate_timestep=cross_gate_timestep,
        )

    def _prepare_cross_attention_timestep(
        self,
        timestep: torch.Tensor | None,
        timestep_scale_multiplier: int,
        batch_size: int,
        hidden_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare cross attention timestep embeddings."""
        timestep = timestep * timestep_scale_multiplier

        av_ca_factor = self.av_ca_timestep_scale_multiplier / timestep_scale_multiplier

        scale_shift_timestep, _ = self.cross_scale_shift_adaln(
            timestep.flatten(),
            hidden_dtype=hidden_dtype,
        )
        scale_shift_timestep = scale_shift_timestep.view(batch_size, -1, scale_shift_timestep.shape[-1])
        gate_noise_timestep, _ = self.cross_gate_adaln(
            timestep.flatten() * av_ca_factor,
            hidden_dtype=hidden_dtype,
        )
        gate_noise_timestep = gate_noise_timestep.view(batch_size, -1, gate_noise_timestep.shape[-1])

        return scale_shift_timestep, gate_noise_timestep
