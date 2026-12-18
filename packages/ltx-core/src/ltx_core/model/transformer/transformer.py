# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
from dataclasses import dataclass, replace

import torch

from ltx_core.guidance.perturbations import BatchedPerturbationConfig, PerturbationType
from ltx_core.model.transformer.adaln import adaln_embedding_coefficient
from ltx_core.model.transformer.attention import Attention, AttentionCallable, AttentionFunction
from ltx_core.model.transformer.feed_forward import FeedForward
from ltx_core.model.transformer.rope import LTXRopeType
from ltx_core.model.transformer.transformer_args import TransformerArgs
from ltx_core.utils import rms_norm


@dataclass
class TransformerConfig:
    dim: int
    heads: int
    d_head: int
    context_dim: int
    apply_gated_attention: bool = False
    cross_attention_adaln: bool = False


class BasicAVTransformerBlock(torch.nn.Module):
    def __init__(
        self,
        idx: int,
        video: TransformerConfig | None = None,
        audio: TransformerConfig | None = None,
        rope_type: LTXRopeType = LTXRopeType.INTERLEAVED,
        norm_eps: float = 1e-6,
        attention_function: AttentionFunction | AttentionCallable = AttentionFunction.DEFAULT,
        skip_av_cross_attention: bool = False,
    ):
        super().__init__()

        self.idx = idx
        self.skip_av_cross_attention = skip_av_cross_attention
        if video is not None:
            self.attn1 = Attention(
                query_dim=video.dim,
                heads=video.heads,
                dim_head=video.d_head,
                context_dim=None,
                rope_type=rope_type,
                norm_eps=norm_eps,
                attention_function=attention_function,
                apply_gated_attention=video.apply_gated_attention,
            )
            self.attn2 = Attention(
                query_dim=video.dim,
                context_dim=video.context_dim,
                heads=video.heads,
                dim_head=video.d_head,
                rope_type=rope_type,
                norm_eps=norm_eps,
                attention_function=attention_function,
                apply_gated_attention=video.apply_gated_attention,
            )
            self.ff = FeedForward(video.dim, dim_out=video.dim)
            video_sst_size = adaln_embedding_coefficient(video.cross_attention_adaln)
            self.scale_shift_table = torch.nn.Parameter(torch.empty(video_sst_size, video.dim))

        if audio is not None:
            self.audio_attn1 = Attention(
                query_dim=audio.dim,
                heads=audio.heads,
                dim_head=audio.d_head,
                context_dim=None,
                rope_type=rope_type,
                norm_eps=norm_eps,
                attention_function=attention_function,
                apply_gated_attention=audio.apply_gated_attention,
            )
            self.audio_attn2 = Attention(
                query_dim=audio.dim,
                context_dim=audio.context_dim,
                heads=audio.heads,
                dim_head=audio.d_head,
                rope_type=rope_type,
                norm_eps=norm_eps,
                attention_function=attention_function,
                apply_gated_attention=audio.apply_gated_attention,
            )
            self.audio_ff = FeedForward(audio.dim, dim_out=audio.dim)
            audio_sst_size = adaln_embedding_coefficient(audio.cross_attention_adaln)
            self.audio_scale_shift_table = torch.nn.Parameter(torch.empty(audio_sst_size, audio.dim))

        if audio is not None and video is not None:
            # Q: Video, K,V: Audio
            self.audio_to_video_attn = Attention(
                query_dim=video.dim,
                context_dim=audio.dim,
                heads=audio.heads,
                dim_head=audio.d_head,
                rope_type=rope_type,
                norm_eps=norm_eps,
                attention_function=attention_function,
                apply_gated_attention=video.apply_gated_attention,
            )

            # Q: Audio, K,V: Video
            self.video_to_audio_attn = Attention(
                query_dim=audio.dim,
                context_dim=video.dim,
                heads=audio.heads,
                dim_head=audio.d_head,
                rope_type=rope_type,
                norm_eps=norm_eps,
                attention_function=attention_function,
                apply_gated_attention=audio.apply_gated_attention,
            )

            self.scale_shift_table_a2v_ca_audio = torch.nn.Parameter(torch.empty(5, audio.dim))
            self.scale_shift_table_a2v_ca_video = torch.nn.Parameter(torch.empty(5, video.dim))

        self.cross_attention_adaln = (video is not None and video.cross_attention_adaln) or (
            audio is not None and audio.cross_attention_adaln
        )

        if self.cross_attention_adaln and video is not None:
            self.prompt_scale_shift_table = torch.nn.Parameter(torch.empty(2, video.dim))
        if self.cross_attention_adaln and audio is not None:
            self.audio_prompt_scale_shift_table = torch.nn.Parameter(torch.empty(2, audio.dim))

        self.norm_eps = norm_eps

    def get_ada_values(
        self, scale_shift_table: torch.Tensor, batch_size: int, timestep: torch.Tensor, indices: slice
    ) -> tuple[torch.Tensor, ...]:
        num_ada_params = scale_shift_table.shape[0]

        ada_values = (
            scale_shift_table[indices].unsqueeze(0).unsqueeze(0).to(device=timestep.device, dtype=timestep.dtype)
            + timestep.reshape(batch_size, timestep.shape[1], num_ada_params, -1)[:, :, indices, :]
        ).unbind(dim=2)
        return ada_values

    def get_av_ca_ada_values(
        self,
        scale_shift_table: torch.Tensor,
        batch_size: int,
        scale_shift_timestep: torch.Tensor,
        gate_timestep: torch.Tensor,
        scale_shift_indices: slice,
        num_scale_shift_values: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scale_shift_ada_values = self.get_ada_values(
            scale_shift_table[:num_scale_shift_values, :], batch_size, scale_shift_timestep, scale_shift_indices
        )
        gate_ada_values = self.get_ada_values(
            scale_shift_table[num_scale_shift_values:, :], batch_size, gate_timestep, slice(None, None)
        )

        scale, shift = (t.squeeze(2) for t in scale_shift_ada_values)
        (gate,) = (t.squeeze(2) for t in gate_ada_values)

        return scale, shift, gate

    def _apply_text_cross_attention(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        attn: AttentionCallable,
        scale_shift_table: torch.Tensor,
        prompt_scale_shift_table: torch.Tensor | None,
        timestep: torch.Tensor,
        prompt_timestep: torch.Tensor | None,
        context_mask: torch.Tensor | None,
        cross_attention_adaln: bool = False,
    ) -> torch.Tensor:
        """Apply text cross-attention, with optional AdaLN modulation."""
        if cross_attention_adaln:
            shift_q, scale_q, gate = self.get_ada_values(scale_shift_table, x.shape[0], timestep, slice(6, 9))
            return apply_cross_attention_adaln(
                x,
                context,
                attn,
                shift_q,
                scale_q,
                gate,
                prompt_scale_shift_table,
                prompt_timestep,
                context_mask,
                self.norm_eps,
            )
        return attn(rms_norm(x, eps=self.norm_eps), context=context, mask=context_mask)

    def _build_audio_ref_prepend_mask(
        self,
        audio: TransformerArgs,
        query_len: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        ref_mask = audio.ref_audio_prepend_mask
        self_mask = audio.self_attention_mask
        if ref_mask is None and self_mask is None:
            return None

        ref_len = audio.ref_audio_prepend_tokens.shape[1]
        if ref_mask is None:
            ref_bias = torch.zeros(audio.x.shape[0], 1, query_len, ref_len, dtype=dtype, device=device)
        else:
            ref_mask = ref_mask.to(device=device).bool()
            if ref_mask.ndim == 2:
                ref_mask = ref_mask[:, None, :].expand(-1, query_len, -1)
            elif ref_mask.ndim != 3:
                raise ValueError(
                    "ref_audio_prepend_mask must have shape (B, T_ref) or (B, T_audio, T_ref), "
                    f"got {tuple(ref_mask.shape)}"
                )
            if ref_mask.shape[1] != query_len or ref_mask.shape[2] != ref_len:
                raise ValueError(
                    "routed ref_audio_prepend_mask must match audio/ref lengths: "
                    f"got {tuple(ref_mask.shape)}, expected (*, {query_len}, {ref_len})"
                )
            ref_bias = torch.where(
                ref_mask[:, None, :, :],
                torch.zeros((), dtype=dtype, device=device),
                torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device),
            )

        if self_mask is None:
            target_bias = torch.zeros(audio.x.shape[0], 1, query_len, query_len, dtype=dtype, device=device)
        else:
            target_bias = self_mask

        return torch.cat([ref_bias, target_bias], dim=-1)

    def forward(  # noqa: PLR0915
        self,
        video: TransformerArgs | None,
        audio: TransformerArgs | None,
        perturbations: BatchedPerturbationConfig | None = None,
        ref_audio_conditioner: torch.nn.Module | None = None,
        av_speaker_conditioner: torch.nn.Module | None = None,
        video_av_speaker_projector: torch.nn.Module | None = None,
        visible_speech_a2v_conditioner: torch.nn.Module | None = None,
        a2v_null_kv_cache_sink: list[tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]] | None = None,
        a2v_null_context_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        a2v_null_mask: torch.Tensor | None = None,
        a2v_native_context_weight: torch.Tensor | None = None,
    ) -> tuple[TransformerArgs | None, TransformerArgs | None]:
        if video is None and audio is None:
            raise ValueError("At least one of video or audio must be provided")

        batch_size = (video or audio).x.shape[0]

        if perturbations is None:
            perturbations = BatchedPerturbationConfig.empty(batch_size)

        vx = video.x if video is not None else None
        ax = audio.x if audio is not None else None

        run_vx = video is not None and video.enabled and vx.numel() > 0
        run_ax = audio is not None and audio.enabled and ax.numel() > 0

        run_a2v = run_vx and (audio is not None and ax.numel() > 0)
        run_v2a = run_ax and (video is not None and vx.numel() > 0)

        if a2v_null_kv_cache_sink is not None and (not run_ax or run_vx):
            raise ValueError("A2V null K/V capture requires an audio-only block forward")
        if a2v_null_context_kv is not None and not run_a2v:
            raise ValueError("A2V null K/V routing requires active video and audio")
        if (a2v_null_context_kv is None) != (a2v_native_context_weight is None):
            raise ValueError(
                "a2v_null_context_kv and a2v_native_context_weight must be provided together"
            )

        if run_vx:
            vshift_msa, vscale_msa, vgate_msa = self.get_ada_values(
                self.scale_shift_table, vx.shape[0], video.timesteps, slice(0, 3)
            )
            norm_vx = rms_norm(vx, eps=self.norm_eps) * (1 + vscale_msa) + vshift_msa
            del vshift_msa, vscale_msa

            all_perturbed = perturbations.all_in_batch(PerturbationType.SKIP_VIDEO_SELF_ATTN, self.idx)
            none_perturbed = not perturbations.any_in_batch(PerturbationType.SKIP_VIDEO_SELF_ATTN, self.idx)
            v_mask = (
                perturbations.mask_like(PerturbationType.SKIP_VIDEO_SELF_ATTN, self.idx, vx)
                if not all_perturbed and not none_perturbed
                else None
            )
            vx = (
                vx
                + self.attn1(
                    norm_vx,
                    pe=video.positional_embeddings,
                    mask=video.self_attention_mask,
                    perturbation_mask=v_mask,
                    all_perturbed=all_perturbed,
                )
                * vgate_msa
            )
            del vgate_msa, norm_vx, v_mask
            vx = vx + self._apply_text_cross_attention(
                vx,
                video.context,
                self.attn2,
                self.scale_shift_table,
                getattr(self, "prompt_scale_shift_table", None),
                video.timesteps,
                video.prompt_timestep,
                video.context_mask,
                cross_attention_adaln=self.cross_attention_adaln,
            )

        if run_ax:
            ashift_msa, ascale_msa, agate_msa = self.get_ada_values(
                self.audio_scale_shift_table, ax.shape[0], audio.timesteps, slice(0, 3)
            )

            norm_ax = rms_norm(ax, eps=self.norm_eps) * (1 + ascale_msa) + ashift_msa
            del ashift_msa, ascale_msa
            all_perturbed = perturbations.all_in_batch(PerturbationType.SKIP_AUDIO_SELF_ATTN, self.idx)
            none_perturbed = not perturbations.any_in_batch(PerturbationType.SKIP_AUDIO_SELF_ATTN, self.idx)
            a_mask = (
                perturbations.mask_like(PerturbationType.SKIP_AUDIO_SELF_ATTN, self.idx, ax)
                if not all_perturbed and not none_perturbed
                else None
            )
            audio_self_context = norm_ax
            audio_self_mask = audio.self_attention_mask
            audio_self_k_pe = audio.positional_embeddings
            if audio.ref_audio_prepend_tokens is not None and not all_perturbed and a_mask is None:
                ref_tokens = audio.ref_audio_prepend_tokens.to(device=norm_ax.device, dtype=norm_ax.dtype)
                audio_self_context = torch.cat([ref_tokens, norm_ax], dim=1)
                if audio.ref_audio_prepend_positional_embeddings is None:
                    raise ValueError("ref_audio_prepend_positional_embeddings is required for ref prepend tokens")
                audio_self_k_pe = tuple(
                    torch.cat([ref_pe, target_pe], dim=-2 if ref_pe.ndim == 4 else 1)
                    for ref_pe, target_pe in zip(
                        audio.ref_audio_prepend_positional_embeddings,
                        audio.positional_embeddings,
                    )
                )
                audio_self_mask = self._build_audio_ref_prepend_mask(
                    audio=audio,
                    query_len=norm_ax.shape[1],
                    dtype=norm_ax.dtype,
                    device=norm_ax.device,
                )
            ax = (
                ax
                + self.audio_attn1(
                    norm_ax,
                    context=audio_self_context,
                    pe=audio.positional_embeddings,
                    k_pe=audio_self_k_pe,
                    mask=audio_self_mask,
                    perturbation_mask=a_mask,
                    all_perturbed=all_perturbed,
                )
                * agate_msa
            )
            del agate_msa, norm_ax, a_mask, audio_self_context, audio_self_mask, audio_self_k_pe
            ax = ax + self._apply_text_cross_attention(
                ax,
                audio.context,
                self.audio_attn2,
                self.audio_scale_shift_table,
                getattr(self, "audio_prompt_scale_shift_table", None),
                audio.timesteps,
                audio.prompt_timestep,
                audio.context_mask,
                cross_attention_adaln=self.cross_attention_adaln,
            )
            if (
                ref_audio_conditioner is not None
                and audio.ref_audio_tokens is not None
                and audio.ref_audio_token_mask is not None
            ):
                ax = ax + ref_audio_conditioner.block_memory_delta(
                    rms_norm(ax, eps=self.norm_eps),
                    ref_audio_tokens=audio.ref_audio_tokens,
                    ref_audio_token_mask=audio.ref_audio_token_mask,
                    dtype=ax.dtype,
                )

        if a2v_null_kv_cache_sink is not None:
            if self.skip_av_cross_attention:
                raise ValueError("Cannot capture A2V null K/V when AV cross-attention is disabled")
            if (
                audio.cross_scale_shift_timestep is None
                or audio.cross_gate_timestep is None
                or audio.cross_positional_embeddings is None
            ):
                raise ValueError("A2V null K/V capture requires audio cross-modality conditioning")
            if audio.speaker_ids is not None:
                raise ValueError("A2V null K/V capture expects the no-speech branch without speaker IDs")
            ax_null_norm = rms_norm(ax, eps=self.norm_eps)
            null_scale, null_shift, _ = self.get_av_ca_ada_values(
                self.scale_shift_table_a2v_ca_audio,
                ax.shape[0],
                audio.cross_scale_shift_timestep,
                audio.cross_gate_timestep,
                slice(0, 2),
            )
            ax_null_scaled = ax_null_norm * (1 + null_scale) + null_shift
            null_kv = self.audio_to_video_attn.project_context_kv(
                ax_null_scaled,
                k_pe=audio.cross_positional_embeddings,
            )
            detached_kv = tuple(item.detach() for item in null_kv)
            null_av_mask = None if audio.av_cross_mask is None else audio.av_cross_mask.detach()
            a2v_null_kv_cache_sink.append((detached_kv, null_av_mask))
            del ax_null_norm, null_scale, null_shift, ax_null_scaled, null_kv

        # Audio - Video cross attention.
        if (run_a2v or run_v2a) and not self.skip_av_cross_attention:
            vx_norm3 = rms_norm(vx, eps=self.norm_eps)
            ax_norm3 = rms_norm(ax, eps=self.norm_eps)

            if run_a2v and not perturbations.all_in_batch(PerturbationType.SKIP_A2V_CROSS_ATTN, self.idx):
                scale_ca_video_a2v, shift_ca_video_a2v, gate_out_a2v = self.get_av_ca_ada_values(
                    self.scale_shift_table_a2v_ca_video,
                    vx.shape[0],
                    video.cross_scale_shift_timestep,
                    video.cross_gate_timestep,
                    slice(0, 2),
                )
                vx_scaled = vx_norm3 * (1 + scale_ca_video_a2v) + shift_ca_video_a2v
                visible_speech_state = None
                if visible_speech_a2v_conditioner is not None:
                    if video.visible_speech_state is None:
                        raise ValueError(
                            "State-conditioned A2V requires video.visible_speech_state"
                        )
                    visible_speech_state = video.visible_speech_state.to(
                        device=vx_scaled.device,
                        dtype=vx_scaled.dtype,
                    )
                    if visible_speech_state.shape != vx_scaled.shape[:2]:
                        raise ValueError(
                            "visible_speech_state must match video tokens: "
                            f"got {tuple(visible_speech_state.shape)}, expected {tuple(vx_scaled.shape[:2])}"
                        )
                    vx_scaled = visible_speech_a2v_conditioner.modulate_query(vx_scaled, visible_speech_state)
                del scale_ca_video_a2v, shift_ca_video_a2v
                if video.visible_speaker_ids is not None and video.visible_role_mask is not None:
                    raise ValueError("Only one video A2V role-conditioning format may be provided")
                if (
                    av_speaker_conditioner is not None
                    and video_av_speaker_projector is not None
                    and video.visible_speaker_ids is not None
                ):
                    visible_speaker_ids = video.visible_speaker_ids.to(device=vx_scaled.device)
                    if visible_speaker_ids.shape != vx_scaled.shape[:2]:
                        raise ValueError(
                            "visible_speaker_ids must match video tokens: "
                            f"got {tuple(visible_speaker_ids.shape)}, expected {tuple(vx_scaled.shape[:2])}"
                        )
                    role_embedding = av_speaker_conditioner(
                        visible_speaker_ids,
                        dtype=vx_scaled.dtype,
                        project=False,
                    )
                    vx_scaled = vx_scaled + video_av_speaker_projector(role_embedding).to(dtype=vx_scaled.dtype)
                elif (
                    av_speaker_conditioner is not None
                    and video_av_speaker_projector is not None
                    and video.visible_role_mask is not None
                ):
                    visible_role_mask = video.visible_role_mask.to(device=vx_scaled.device, dtype=vx_scaled.dtype)
                    if visible_role_mask.shape[:2] != vx_scaled.shape[:2]:
                        raise ValueError(
                            "visible_role_mask must match video tokens: "
                            f"got {tuple(visible_role_mask.shape[:2])}, expected {tuple(vx_scaled.shape[:2])}"
                        )
                    if visible_role_mask.ndim != 3 or visible_role_mask.shape[-1] == 0:
                        raise ValueError(
                            "visible_role_mask must have shape (batch, video_tokens, role_channels)"
                        )
                    role_ids = torch.arange(
                        1,
                        visible_role_mask.shape[-1] + 1,
                        device=vx_scaled.device,
                    )
                    role_basis = av_speaker_conditioner(
                        role_ids,
                        dtype=vx_scaled.dtype,
                        project=False,
                    )
                    role_embedding = visible_role_mask @ role_basis
                    video_role_condition = video_av_speaker_projector(role_embedding).to(dtype=vx_scaled.dtype)
                    video_role_condition = video_role_condition * visible_role_mask.any(dim=-1, keepdim=True)
                    vx_scaled = vx_scaled + video_role_condition

                scale_ca_audio_a2v, shift_ca_audio_a2v, _ = self.get_av_ca_ada_values(
                    self.scale_shift_table_a2v_ca_audio,
                    ax.shape[0],
                    audio.cross_scale_shift_timestep,
                    audio.cross_gate_timestep,
                    slice(0, 2),
                )
                ax_scaled = ax_norm3 * (1 + scale_ca_audio_a2v) + shift_ca_audio_a2v
                del scale_ca_audio_a2v, shift_ca_audio_a2v
                if av_speaker_conditioner is not None and audio.speaker_ids is not None:
                    audio_speaker_ids = audio.speaker_ids.to(device=ax_scaled.device)
                    audio_role_condition = av_speaker_conditioner(
                        audio_speaker_ids,
                        dtype=ax_scaled.dtype,
                    )
                    if video.visible_role_mask is not None:
                        audio_role_condition = audio_role_condition * audio_speaker_ids.ne(0).unsqueeze(-1)
                    ax_scaled = ax_scaled + audio_role_condition
                a2v_mask = perturbations.mask_like(PerturbationType.SKIP_A2V_CROSS_ATTN, self.idx, vx)
                a2v_response = self.audio_to_video_attn(
                    vx_scaled,
                    context=ax_scaled,
                    pe=video.cross_positional_embeddings,
                    k_pe=audio.cross_positional_embeddings,
                    mask=audio.av_cross_mask,
                    null_context_kv=a2v_null_context_kv,
                    null_mask=a2v_null_mask,
                    native_context_weight=a2v_native_context_weight,
                    query_temperature=video.a2v_query_temperature,
                    temporal_null_mask=video.a2v_temporal_null_mask,
                    query_time_positions=video.cross_time_positions,
                    context_time_positions=audio.cross_time_positions,
                    selective_temporal_state=video.visible_speech_state,
                )
                a2v_delta = a2v_response * gate_out_a2v * a2v_mask
                if video.a2v_residual_gate is not None:
                    residual_gate = video.a2v_residual_gate.to(device=a2v_delta.device, dtype=a2v_delta.dtype)
                    if residual_gate.shape != a2v_delta.shape[:2]:
                        raise ValueError(
                            "a2v_residual_gate must match video tokens: "
                            f"got {tuple(residual_gate.shape)}, expected {tuple(a2v_delta.shape[:2])}"
                        )
                    a2v_delta = a2v_delta * residual_gate.unsqueeze(-1)
                vx = vx + a2v_delta
                del gate_out_a2v, a2v_mask, a2v_response, a2v_delta, vx_scaled, ax_scaled

            if run_v2a and not perturbations.all_in_batch(PerturbationType.SKIP_V2A_CROSS_ATTN, self.idx):
                scale_ca_audio_v2a, shift_ca_audio_v2a, gate_out_v2a = self.get_av_ca_ada_values(
                    self.scale_shift_table_a2v_ca_audio,
                    ax.shape[0],
                    audio.cross_scale_shift_timestep,
                    audio.cross_gate_timestep,
                    slice(2, 4),
                )
                ax_scaled = ax_norm3 * (1 + scale_ca_audio_v2a) + shift_ca_audio_v2a
                del scale_ca_audio_v2a, shift_ca_audio_v2a
                scale_ca_video_v2a, shift_ca_video_v2a, _ = self.get_av_ca_ada_values(
                    self.scale_shift_table_a2v_ca_video,
                    vx.shape[0],
                    video.cross_scale_shift_timestep,
                    video.cross_gate_timestep,
                    slice(2, 4),
                )
                vx_scaled = vx_norm3 * (1 + scale_ca_video_v2a) + shift_ca_video_v2a
                del scale_ca_video_v2a, shift_ca_video_v2a
                v2a_mask = perturbations.mask_like(PerturbationType.SKIP_V2A_CROSS_ATTN, self.idx, ax)
                ax = ax + (
                    self.video_to_audio_attn(
                        ax_scaled,
                        context=vx_scaled,
                        pe=audio.cross_positional_embeddings,
                        k_pe=video.cross_positional_embeddings,
                        mask=audio.av_cross_mask.transpose(-1, -2) if audio.av_cross_mask is not None else None,
                    )
                    * gate_out_v2a
                    * v2a_mask
                )
                del gate_out_v2a, v2a_mask, ax_scaled, vx_scaled

            del vx_norm3, ax_norm3

        if run_vx:
            vshift_mlp, vscale_mlp, vgate_mlp = self.get_ada_values(
                self.scale_shift_table, vx.shape[0], video.timesteps, slice(3, 6)
            )
            vx_scaled = rms_norm(vx, eps=self.norm_eps) * (1 + vscale_mlp) + vshift_mlp
            vx = vx + self.ff(vx_scaled) * vgate_mlp

            del vshift_mlp, vscale_mlp, vgate_mlp, vx_scaled

        if run_ax:
            ashift_mlp, ascale_mlp, agate_mlp = self.get_ada_values(
                self.audio_scale_shift_table, ax.shape[0], audio.timesteps, slice(3, 6)
            )
            ax_scaled = rms_norm(ax, eps=self.norm_eps) * (1 + ascale_mlp) + ashift_mlp
            ref_gate = None
            if audio.ref_audio_adaln is not None:
                ref_shift, ref_scale, ref_gate = audio.ref_audio_adaln.chunk(3, dim=-1)
                ax_scaled = ax_scaled * (1 + ref_scale) + ref_shift
            audio_ff_out = self.audio_ff(ax_scaled)
            if ref_gate is not None:
                audio_ff_out = audio_ff_out * (1 + ref_gate)
            ax = ax + audio_ff_out * agate_mlp

            del ashift_mlp, ascale_mlp, agate_mlp, ax_scaled, audio_ff_out, ref_gate

        return replace(video, x=vx) if video is not None else None, replace(audio, x=ax) if audio is not None else None


def apply_cross_attention_adaln(
    x: torch.Tensor,
    context: torch.Tensor,
    attn: AttentionCallable,
    q_shift: torch.Tensor,
    q_scale: torch.Tensor,
    q_gate: torch.Tensor,
    prompt_scale_shift_table: torch.Tensor,
    prompt_timestep: torch.Tensor,
    context_mask: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    batch_size = x.shape[0]
    shift_kv, scale_kv = (
        prompt_scale_shift_table[None, None].to(device=x.device, dtype=x.dtype)
        + prompt_timestep.reshape(batch_size, prompt_timestep.shape[1], 2, -1)
    ).unbind(dim=2)
    attn_input = rms_norm(x, eps=norm_eps) * (1 + q_scale) + q_shift
    encoder_hidden_states = context * (1 + scale_kv) + shift_kv
    return attn(attn_input, context=encoder_hidden_states, mask=context_mask) * q_gate
