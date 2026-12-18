# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
from enum import Enum
from dataclasses import replace as dataclass_replace

import torch

from ltx_core.guidance.perturbations import BatchedPerturbationConfig
from ltx_core.model.transformer.adaln import AdaLayerNormSingle, adaln_embedding_coefficient
from ltx_core.model.transformer.attention import Attention, AttentionCallable, AttentionFunction
from ltx_core.model.transformer.modality import Modality
from ltx_core.model.transformer.rope import LTXRopeType
from ltx_core.model.transformer.transformer import BasicAVTransformerBlock, TransformerConfig
from ltx_core.model.transformer.transformer_args import (
    MultiModalTransformerArgsPreprocessor,
    TransformerArgs,
    TransformerArgsPreprocessor,
)
from ltx_core.utils import to_denoised


SPEAKER_ROUTED_REF_MODES = {
    "block_token_cross_attn",
    "speaker_routed_block_token_cross_attn",
    "scheduled_speaker_routed_block_token_cross_attn",
}


class LTXModelType(Enum):
    AudioVideo = "ltx av model"
    VideoOnly = "ltx video only model"
    AudioOnly = "ltx audio only model"

    def is_video_enabled(self) -> bool:
        return self in (LTXModelType.AudioVideo, LTXModelType.VideoOnly)

    def is_audio_enabled(self) -> bool:
        return self in (LTXModelType.AudioVideo, LTXModelType.AudioOnly)


class LTXModel(torch.nn.Module):
    """
    LTX model transformer implementation.
    This class implements the transformer blocks for the LTX model.
    """

    def __init__(  # noqa: PLR0913
        self,
        *,
        model_type: LTXModelType = LTXModelType.AudioVideo,
        num_attention_heads: int = 32,
        attention_head_dim: int = 128,
        in_channels: int = 128,
        out_channels: int = 128,
        num_layers: int = 48,
        cross_attention_dim: int = 4096,
        norm_eps: float = 1e-06,
        attention_type: AttentionFunction | AttentionCallable = AttentionFunction.DEFAULT,
        positional_embedding_theta: float = 10000.0,
        positional_embedding_max_pos: list[int] | None = None,
        timestep_scale_multiplier: int = 1000,
        use_middle_indices_grid: bool = True,
        audio_num_attention_heads: int = 32,
        audio_attention_head_dim: int = 64,
        audio_in_channels: int = 128,
        audio_out_channels: int = 128,
        audio_cross_attention_dim: int = 2048,
        audio_positional_embedding_max_pos: list[int] | None = None,
        av_ca_timestep_scale_multiplier: int = 1,
        rope_type: LTXRopeType = LTXRopeType.INTERLEAVED,
        double_precision_rope: bool = False,
        apply_gated_attention: bool = False,
        caption_projection: torch.nn.Module | None = None,
        audio_caption_projection: torch.nn.Module | None = None,
        cross_attention_adaln: bool = False,
        skip_av_cross_attention: bool = False,
    ):
        super().__init__()
        self._enable_gradient_checkpointing = False
        self.cross_attention_adaln = cross_attention_adaln
        self.skip_av_cross_attention = skip_av_cross_attention
        self.use_middle_indices_grid = use_middle_indices_grid
        self.rope_type = rope_type
        self.double_precision_rope = double_precision_rope
        self.timestep_scale_multiplier = timestep_scale_multiplier
        self.positional_embedding_theta = positional_embedding_theta
        self.model_type = model_type
        cross_pe_max_pos = None
        if model_type.is_video_enabled():
            if positional_embedding_max_pos is None:
                positional_embedding_max_pos = [20, 2048, 2048]
            self.positional_embedding_max_pos = positional_embedding_max_pos
            self.num_attention_heads = num_attention_heads
            self.inner_dim = num_attention_heads * attention_head_dim
            self._init_video(
                in_channels=in_channels,
                out_channels=out_channels,
                norm_eps=norm_eps,
                caption_projection=caption_projection,
            )

        if model_type.is_audio_enabled():
            if audio_positional_embedding_max_pos is None:
                audio_positional_embedding_max_pos = [20]
            self.audio_positional_embedding_max_pos = audio_positional_embedding_max_pos
            self.audio_num_attention_heads = audio_num_attention_heads
            self.audio_inner_dim = self.audio_num_attention_heads * audio_attention_head_dim
            self._init_audio(
                in_channels=audio_in_channels,
                out_channels=audio_out_channels,
                norm_eps=norm_eps,
                caption_projection=audio_caption_projection,
            )

        if model_type.is_video_enabled() and model_type.is_audio_enabled():
            cross_pe_max_pos = max(self.positional_embedding_max_pos[0], self.audio_positional_embedding_max_pos[0])
            self.av_ca_timestep_scale_multiplier = av_ca_timestep_scale_multiplier
            self.audio_cross_attention_dim = audio_cross_attention_dim
            self._init_audio_video(num_scale_shift_values=4)

        self._init_preprocessors(cross_pe_max_pos)
        # Initialize transformer blocks
        self._init_transformer_blocks(
            num_layers=num_layers,
            attention_head_dim=attention_head_dim if model_type.is_video_enabled() else 0,
            cross_attention_dim=cross_attention_dim,
            audio_attention_head_dim=audio_attention_head_dim if model_type.is_audio_enabled() else 0,
            audio_cross_attention_dim=audio_cross_attention_dim,
            norm_eps=norm_eps,
            attention_type=attention_type,
            apply_gated_attention=apply_gated_attention,
            skip_av_cross_attention=skip_av_cross_attention,
        )
        self._a2v_null_kv_cache: list[
            tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]
        ] = []
        self._a2v_null_capture_active = False
        self._a2v_null_route_active = False
        self._a2v_null_video_reference: Modality | None = None
        self._a2v_null_route_strength = 1.0

    def begin_a2v_null_kv_capture(self, video_reference: Modality) -> None:
        """Start one audio-only no-speech pass that captures per-block A2V K/V."""
        if self.training or self._enable_gradient_checkpointing:
            raise ValueError("A2V semantic-null K/V capture is inference-only")
        if self._a2v_null_capture_active or self._a2v_null_route_active:
            raise RuntimeError("Clear the previous A2V semantic-null cache before starting a new capture")
        if self.skip_av_cross_attention:
            raise ValueError("A2V semantic-null K/V capture requires AV cross-attention")
        self._a2v_null_kv_cache = []
        self._a2v_null_video_reference = video_reference
        self._a2v_null_capture_active = True

    def finish_a2v_null_kv_capture(self) -> None:
        """Finish capture and validate that every transformer block produced K/V."""
        if not self._a2v_null_capture_active:
            raise RuntimeError("No A2V semantic-null K/V capture is active")
        self._a2v_null_capture_active = False
        self._a2v_null_video_reference = None
        if len(self._a2v_null_kv_cache) != len(self.transformer_blocks):
            captured = len(self._a2v_null_kv_cache)
            self._a2v_null_kv_cache = []
            raise RuntimeError(
                f"Captured {captured} A2V semantic-null K/V entries for "
                f"{len(self.transformer_blocks)} blocks"
            )

    def activate_a2v_null_kv_routing(self, route_strength: float = 1.0) -> None:
        """Route active off-screen-speech queries toward cached no-speech audio attention."""
        if self._a2v_null_capture_active:
            raise RuntimeError("Finish A2V semantic-null K/V capture before activating routing")
        if len(self._a2v_null_kv_cache) != len(self.transformer_blocks):
            raise RuntimeError("A complete A2V semantic-null K/V cache is required")
        if not 0.0 <= route_strength <= 1.0:
            raise ValueError("A2V semantic-null route_strength must lie in [0, 1]")
        self._a2v_null_route_strength = float(route_strength)
        self._a2v_null_route_active = True

    def deactivate_a2v_null_kv_routing(self) -> None:
        """Disable routing while preserving the step-local null K/V cache."""
        self._a2v_null_route_active = False
        self._a2v_null_video_reference = None
        self._a2v_null_route_strength = 1.0

    def clear_a2v_null_kv_cache(self) -> None:
        """Clear step-local K/V and all semantic-null routing state."""
        self._a2v_null_kv_cache = []
        self._a2v_null_capture_active = False
        self._a2v_null_route_active = False
        self._a2v_null_video_reference = None
        self._a2v_null_route_strength = 1.0

    def a2v_null_kv_cache_bytes(self) -> int:
        """Return the storage occupied by the current projected K/V cache."""
        return sum(
            tensor.numel() * tensor.element_size()
            for kv, _ in self._a2v_null_kv_cache for tensor in kv
        )

    @property
    def _adaln_embedding_coefficient(self) -> int:
        return adaln_embedding_coefficient(self.cross_attention_adaln)

    def enable_audio_speaker_conditioning(
        self,
        max_speakers: int = 8,
        hidden_dim: int = 128,
        init_scale: float = 0.0,
    ) -> None:
        """Attach a lightweight active-speaker conditioner for audio latents.

        The conditioner is intentionally optional so existing checkpoints and
        inference paths are unchanged unless explicitly enabled. Speaker id 0 is
        reserved for none/no-speech/room tone; ids 1..N map to character labels.
        """
        if not self.model_type.is_audio_enabled():
            raise ValueError("Audio speaker conditioning requires an audio-enabled model")
        self.audio_speaker_conditioner = AudioSpeakerConditioner(
            num_speakers=max_speakers + 1,
            audio_dim=self.audio_patchify_proj.in_features,
            hidden_dim=hidden_dim,
            init_scale=init_scale,
        )

    def enable_audio_av_speaker_conditioning(
        self,
        max_speakers: int = 8,
        hidden_dim: int = 128,
        init_scale: float = 0.0,
    ) -> None:
        """Attach active-speaker conditioning to audio K/V for video-query cross-attn.

        This conditioner is applied only to the audio context used by the
        video-query/audio-key-value cross-attention path. It leaves the audio
        latent input path unchanged.
        """
        if not self.model_type.is_audio_enabled():
            raise ValueError("Audio AV speaker conditioning requires an audio-enabled model")
        self.audio_av_speaker_conditioner = AudioSpeakerConditioner(
            num_speakers=max_speakers + 1,
            audio_dim=self.audio_inner_dim,
            hidden_dim=hidden_dim,
            init_scale=init_scale,
        )

    def enable_video_av_visible_speaker_conditioning(
        self,
        hidden_dim: int = 128,
        init_scale: float = 0.0,
    ) -> None:
        """Project the shared A2V speaker embedding into the video-query space."""
        if not (self.model_type.is_audio_enabled() and self.model_type.is_video_enabled()):
            raise ValueError("Video visible-speaker conditioning requires an audio-video model")
        self.video_av_speaker_projector = torch.nn.Linear(hidden_dim, self.inner_dim)
        torch.nn.init.zeros_(self.video_av_speaker_projector.bias)
        if init_scale == 0.0:
            torch.nn.init.zeros_(self.video_av_speaker_projector.weight)
        else:
            torch.nn.init.normal_(self.video_av_speaker_projector.weight, mean=0.0, std=init_scale)

    def enable_visible_speech_a2v_conditioning(
        self,
        init_scale: float = 0.0,
    ) -> None:
        """Attach a scalar visible-speech channel to the mouth-driving A2V path.

        State zero is an active quiet/off-screen condition, not a request to
        remove the A2V residual. The conditioner changes how video queries read
        the existing audio K/V stream; both states still use the same A2V path.
        """
        if not (self.model_type.is_audio_enabled() and self.model_type.is_video_enabled()):
            raise ValueError("Visible-speech A2V conditioning requires an audio-video model")
        self.visible_speech_a2v_conditioner = VisibleSpeechA2VConditioner(
            video_dim=self.inner_dim,
            init_scale=init_scale,
        )

    def enable_audio_ref_conditioning(
        self,
        max_speakers: int = 8,
        ref_dim: int = 128,
        hidden_dim: int = 256,
        init_scale: float = 0.0,
        mode: str = "additive",
        attention_bias: float = 0.0,
        mask_schedule: str = "none",
        mask_switch_ratio: float = 0.5,
        late_cross_speaker_bias: float = -6.0,
    ) -> None:
        """Attach per-character ref-audio conditioning for audio latents.

        The conditioner consumes a per-sample table of pooled ref-audio latent
        embeddings and selects the active row with the same per-token speaker ids
        used by active-speaker conditioning. ``attention_bias`` is added to
        allowed ref-attention logits only; masked refs remain hard-blocked.
        Missing refs produce zero output.
        """
        if not self.model_type.is_audio_enabled():
            raise ValueError("Audio ref conditioning requires an audio-enabled model")
        self.audio_ref_conditioner = AudioRefConditioner(
            num_speakers=max_speakers + 1,
            ref_dim=ref_dim,
            audio_dim=self.audio_patchify_proj.in_features,
            inner_dim=self.audio_inner_dim,
            hidden_dim=hidden_dim,
            init_scale=init_scale,
            mode=mode,
            attention_bias=attention_bias,
            mask_schedule=mask_schedule,
            mask_switch_ratio=mask_switch_ratio,
            late_cross_speaker_bias=late_cross_speaker_bias,
        )
        self.audio_ref_conditioning_mode = mode
        self.audio_ref_scale = 1.0
        self.audio_ref_attention_bias = attention_bias

    def enable_audio_ref_mel_prepend_conditioning(
        self,
        ref_dim: int = 100,
        hidden_dim: int = 256,
        init_scale: float = 0.0,
        force: bool = False,
    ) -> None:
        """Attach Audio-Omni-style reference mel tokens as audio self-attn KV prefix."""
        if not self.model_type.is_audio_enabled():
            raise ValueError("Audio ref mel prepend conditioning requires an audio-enabled model")
        existing = getattr(self, "audio_ref_prepend_conditioner", None)
        if existing is not None and not force:
            if getattr(existing, "ref_dim", ref_dim) != ref_dim:
                raise ValueError(
                    "Existing audio_ref_prepend_conditioner has ref_dim="
                    f"{getattr(existing, 'ref_dim', 'unknown')}, requested ref_dim={ref_dim}"
                )
            return
        self.audio_ref_prepend_conditioner = AudioRefPrependConditioner(
            ref_dim=ref_dim,
            inner_dim=self.audio_inner_dim,
            hidden_dim=hidden_dim,
            init_scale=init_scale,
        )

    def _init_video(
        self,
        in_channels: int,
        out_channels: int,
        norm_eps: float,
        caption_projection: torch.nn.Module | None = None,
    ) -> None:
        """Initialize video-specific components."""
        # Video input components
        self.patchify_proj = torch.nn.Linear(in_channels, self.inner_dim, bias=True)
        if caption_projection is not None:
            self.caption_projection = caption_projection

        self.adaln_single = AdaLayerNormSingle(self.inner_dim, embedding_coefficient=self._adaln_embedding_coefficient)

        self.prompt_adaln_single = (
            AdaLayerNormSingle(self.inner_dim, embedding_coefficient=2) if self.cross_attention_adaln else None
        )

        # Video output components
        self.scale_shift_table = torch.nn.Parameter(torch.empty(2, self.inner_dim))
        self.norm_out = torch.nn.LayerNorm(self.inner_dim, elementwise_affine=False, eps=norm_eps)
        self.proj_out = torch.nn.Linear(self.inner_dim, out_channels)

    def _init_audio(
        self,
        in_channels: int,
        out_channels: int,
        norm_eps: float,
        caption_projection: torch.nn.Module | None = None,
    ) -> None:
        """Initialize audio-specific components."""

        # Audio input components
        self.audio_patchify_proj = torch.nn.Linear(in_channels, self.audio_inner_dim, bias=True)
        if caption_projection is not None:
            self.audio_caption_projection = caption_projection

        self.audio_adaln_single = AdaLayerNormSingle(
            self.audio_inner_dim,
            embedding_coefficient=self._adaln_embedding_coefficient,
        )

        self.audio_prompt_adaln_single = (
            AdaLayerNormSingle(self.audio_inner_dim, embedding_coefficient=2) if self.cross_attention_adaln else None
        )

        # Audio output components
        self.audio_scale_shift_table = torch.nn.Parameter(torch.empty(2, self.audio_inner_dim))
        self.audio_norm_out = torch.nn.LayerNorm(self.audio_inner_dim, elementwise_affine=False, eps=norm_eps)
        self.audio_proj_out = torch.nn.Linear(self.audio_inner_dim, out_channels)
        self.enable_audio_speaker_conditioning(max_speakers=8)
        self.enable_audio_av_speaker_conditioning(max_speakers=8)
        self.enable_audio_ref_conditioning(max_speakers=8)
        self.enable_audio_ref_mel_prepend_conditioning()

    def _init_audio_video(
        self,
        num_scale_shift_values: int,
    ) -> None:
        """Initialize audio-video cross-attention components."""
        self.av_ca_video_scale_shift_adaln_single = AdaLayerNormSingle(
            self.inner_dim,
            embedding_coefficient=num_scale_shift_values,
        )

        self.av_ca_audio_scale_shift_adaln_single = AdaLayerNormSingle(
            self.audio_inner_dim,
            embedding_coefficient=num_scale_shift_values,
        )

        self.av_ca_a2v_gate_adaln_single = AdaLayerNormSingle(
            self.inner_dim,
            embedding_coefficient=1,
        )

        self.av_ca_v2a_gate_adaln_single = AdaLayerNormSingle(
            self.audio_inner_dim,
            embedding_coefficient=1,
        )
        self.enable_video_av_visible_speaker_conditioning()

    def _init_preprocessors(
        self,
        cross_pe_max_pos: int | None = None,
    ) -> None:
        """Initialize preprocessors for LTX."""

        if self.model_type.is_video_enabled() and self.model_type.is_audio_enabled():
            self.video_args_preprocessor = MultiModalTransformerArgsPreprocessor(
                patchify_proj=self.patchify_proj,
                adaln=self.adaln_single,
                cross_scale_shift_adaln=self.av_ca_video_scale_shift_adaln_single,
                cross_gate_adaln=self.av_ca_a2v_gate_adaln_single,
                inner_dim=self.inner_dim,
                max_pos=self.positional_embedding_max_pos,
                num_attention_heads=self.num_attention_heads,
                cross_pe_max_pos=cross_pe_max_pos,
                use_middle_indices_grid=self.use_middle_indices_grid,
                audio_cross_attention_dim=self.audio_cross_attention_dim,
                timestep_scale_multiplier=self.timestep_scale_multiplier,
                double_precision_rope=self.double_precision_rope,
                positional_embedding_theta=self.positional_embedding_theta,
                rope_type=self.rope_type,
                av_ca_timestep_scale_multiplier=self.av_ca_timestep_scale_multiplier,
                caption_projection=getattr(self, "caption_projection", None),
                prompt_adaln=getattr(self, "prompt_adaln_single", None),
            )
            self.audio_args_preprocessor = MultiModalTransformerArgsPreprocessor(
                patchify_proj=self.audio_patchify_proj,
                adaln=self.audio_adaln_single,
                cross_scale_shift_adaln=self.av_ca_audio_scale_shift_adaln_single,
                cross_gate_adaln=self.av_ca_v2a_gate_adaln_single,
                inner_dim=self.audio_inner_dim,
                max_pos=self.audio_positional_embedding_max_pos,
                num_attention_heads=self.audio_num_attention_heads,
                cross_pe_max_pos=cross_pe_max_pos,
                use_middle_indices_grid=self.use_middle_indices_grid,
                audio_cross_attention_dim=self.audio_cross_attention_dim,
                timestep_scale_multiplier=self.timestep_scale_multiplier,
                double_precision_rope=self.double_precision_rope,
                positional_embedding_theta=self.positional_embedding_theta,
                rope_type=self.rope_type,
                av_ca_timestep_scale_multiplier=self.av_ca_timestep_scale_multiplier,
                caption_projection=getattr(self, "audio_caption_projection", None),
                prompt_adaln=getattr(self, "audio_prompt_adaln_single", None),
            )
        elif self.model_type.is_video_enabled():
            self.video_args_preprocessor = TransformerArgsPreprocessor(
                patchify_proj=self.patchify_proj,
                adaln=self.adaln_single,
                inner_dim=self.inner_dim,
                max_pos=self.positional_embedding_max_pos,
                num_attention_heads=self.num_attention_heads,
                use_middle_indices_grid=self.use_middle_indices_grid,
                timestep_scale_multiplier=self.timestep_scale_multiplier,
                double_precision_rope=self.double_precision_rope,
                positional_embedding_theta=self.positional_embedding_theta,
                rope_type=self.rope_type,
                caption_projection=getattr(self, "caption_projection", None),
                prompt_adaln=getattr(self, "prompt_adaln_single", None),
            )
        elif self.model_type.is_audio_enabled():
            self.audio_args_preprocessor = TransformerArgsPreprocessor(
                patchify_proj=self.audio_patchify_proj,
                adaln=self.audio_adaln_single,
                inner_dim=self.audio_inner_dim,
                max_pos=self.audio_positional_embedding_max_pos,
                num_attention_heads=self.audio_num_attention_heads,
                use_middle_indices_grid=self.use_middle_indices_grid,
                timestep_scale_multiplier=self.timestep_scale_multiplier,
                double_precision_rope=self.double_precision_rope,
                positional_embedding_theta=self.positional_embedding_theta,
                rope_type=self.rope_type,
                caption_projection=getattr(self, "audio_caption_projection", None),
                prompt_adaln=getattr(self, "audio_prompt_adaln_single", None),
            )

    def _init_transformer_blocks(
        self,
        num_layers: int,
        attention_head_dim: int,
        cross_attention_dim: int,
        audio_attention_head_dim: int,
        audio_cross_attention_dim: int,
        norm_eps: float,
        attention_type: AttentionFunction | AttentionCallable,
        apply_gated_attention: bool,
        skip_av_cross_attention: bool = False,
    ) -> None:
        """Initialize transformer blocks for LTX."""
        video_config = (
            TransformerConfig(
                dim=self.inner_dim,
                heads=self.num_attention_heads,
                d_head=attention_head_dim,
                context_dim=cross_attention_dim,
                apply_gated_attention=apply_gated_attention,
                cross_attention_adaln=self.cross_attention_adaln,
            )
            if self.model_type.is_video_enabled()
            else None
        )
        audio_config = (
            TransformerConfig(
                dim=self.audio_inner_dim,
                heads=self.audio_num_attention_heads,
                d_head=audio_attention_head_dim,
                context_dim=audio_cross_attention_dim,
                apply_gated_attention=apply_gated_attention,
                cross_attention_adaln=self.cross_attention_adaln,
            )
            if self.model_type.is_audio_enabled()
            else None
        )
        self.transformer_blocks = torch.nn.ModuleList(
            [
                BasicAVTransformerBlock(
                    idx=idx,
                    video=video_config,
                    audio=audio_config,
                    rope_type=self.rope_type,
                    norm_eps=norm_eps,
                    attention_function=attention_type,
                    skip_av_cross_attention=skip_av_cross_attention,
                )
                for idx in range(num_layers)
            ]
        )

    def set_gradient_checkpointing(self, enable: bool) -> None:
        """Enable or disable gradient checkpointing for transformer blocks.
        Gradient checkpointing trades compute for memory by recomputing activations
        during the backward pass instead of storing them. This can significantly
        reduce memory usage at the cost of ~20-30% slower training.
        Args:
            enable: Whether to enable gradient checkpointing
        """
        self._enable_gradient_checkpointing = enable

    def set_skip_av_cross_attention(self, skip: bool) -> None:
        """Enable or disable audio-video cross-attention in all transformer blocks.

        When skip=True, both audio-to-video and video-to-audio cross-attention
        layers are bypassed during the forward pass. Audio and video still process
        independently through their own self-attention and text cross-attention.

        Args:
            skip: Whether to skip AV cross-attention
        """
        self.skip_av_cross_attention = skip
        for block in self.transformer_blocks:
            block.skip_av_cross_attention = skip

    def _process_transformer_blocks(
        self,
        video: TransformerArgs | None,
        audio: TransformerArgs | None,
        perturbations: BatchedPerturbationConfig,
    ) -> tuple[TransformerArgs, TransformerArgs]:
        """Process transformer blocks for LTXAV."""

        ref_audio_conditioner = (
            self.audio_ref_conditioner
            if getattr(self, "audio_ref_conditioning_mode", "additive") in SPEAKER_ROUTED_REF_MODES
            else None
        )
        av_speaker_conditioner = getattr(self, "audio_av_speaker_conditioner", None)
        video_av_speaker_projector = getattr(self, "video_av_speaker_projector", None)
        visible_speech_a2v_conditioner = getattr(self, "visible_speech_a2v_conditioner", None)

        capture_sink = self._a2v_null_kv_cache if self._a2v_null_capture_active else None
        native_context_weight = None
        if self._a2v_null_route_active:
            if video is None or audio is None or not video.enabled or not audio.enabled:
                raise ValueError("A2V semantic-null routing requires enabled video and audio")
            if video.a2v_null_route_gate is None:
                raise ValueError("A2V semantic-null routing requires video.a2v_null_route_gate")
            route_gate = video.a2v_null_route_gate.to(device=video.x.device, dtype=video.x.dtype)
            if route_gate.shape != video.x.shape[:2]:
                raise ValueError(
                    "a2v_null_route_gate must match video tokens for A2V semantic-null routing: "
                    f"got {tuple(route_gate.shape)}, expected {tuple(video.x.shape[:2])}"
                )
            if not torch.isfinite(route_gate).all() or torch.any((route_gate < 0) | (route_gate > 1)):
                raise ValueError("a2v_null_route_gate must be finite and lie in [0, 1]")
            native_context_weight = 1.0 - self._a2v_null_route_strength * route_gate
        dual_suffix_start = getattr(self, "a2v_dual_suffix_start_block", None)
        if dual_suffix_start is not None and dual_suffix_start >= 0:
            if capture_sink is not None or self._a2v_null_route_active:
                raise ValueError("A2V semantic-null K/V is incompatible with A2V dual suffix")
            return self._process_a2v_dual_suffix_blocks(
                video=video,
                audio=audio,
                perturbations=perturbations,
                ref_audio_conditioner=ref_audio_conditioner,
                av_speaker_conditioner=av_speaker_conditioner,
                video_av_speaker_projector=video_av_speaker_projector,
                visible_speech_a2v_conditioner=visible_speech_a2v_conditioner,
                start_block=dual_suffix_start,
            )

        # Process transformer blocks
        for block_index, block in enumerate(self.transformer_blocks):
            null_context_kv = None
            null_mask = None
            if self._a2v_null_route_active:
                null_context_kv, null_mask = self._a2v_null_kv_cache[block_index]
            if self._enable_gradient_checkpointing and self.training:
                # Use gradient checkpointing to save memory during training.
                # With use_reentrant=False, we can pass dataclasses directly -
                # PyTorch will track all tensor leaves in the computation graph.
                video, audio = torch.utils.checkpoint.checkpoint(
                    block,
                    video,
                    audio,
                    perturbations,
                    ref_audio_conditioner,
                    av_speaker_conditioner,
                    video_av_speaker_projector,
                    visible_speech_a2v_conditioner,
                    use_reentrant=False,
                )
            else:
                video, audio = block(
                    video=video,
                    audio=audio,
                    perturbations=perturbations,
                    ref_audio_conditioner=ref_audio_conditioner,
                    av_speaker_conditioner=av_speaker_conditioner,
                    video_av_speaker_projector=video_av_speaker_projector,
                    visible_speech_a2v_conditioner=visible_speech_a2v_conditioner,
                    a2v_null_kv_cache_sink=capture_sink,
                    a2v_null_context_kv=null_context_kv,
                    a2v_null_mask=null_mask,
                    a2v_native_context_weight=native_context_weight,
                )

        return video, audio

    def _process_a2v_dual_suffix_blocks(
        self,
        *,
        video: TransformerArgs | None,
        audio: TransformerArgs | None,
        perturbations: BatchedPerturbationConfig,
        ref_audio_conditioner: torch.nn.Module | None,
        av_speaker_conditioner: torch.nn.Module | None,
        video_av_speaker_projector: torch.nn.Module | None,
        visible_speech_a2v_conditioner: torch.nn.Module | None,
        start_block: int,
    ) -> tuple[TransformerArgs, TransformerArgs]:
        """Run a native speech/reference suffix and an isolated quiet suffix.

        The shared prefix is always native A2V. In the suffix, the reference
        branch never consumes quiet-controlled video or audio states. The quiet
        branch starts each block with reference state-one video tokens and the
        reference audio state, then keeps only its state-zero video outputs.
        """
        if self.training or self._enable_gradient_checkpointing:
            raise ValueError("A2V dual suffix is inference-only")
        if video is None or audio is None or not video.enabled or not audio.enabled:
            raise ValueError("A2V dual suffix requires enabled video and audio")
        if video.visible_speech_state is None:
            raise ValueError("A2V dual suffix requires visible_speech_state")
        if video.a2v_query_temperature is None:
            raise ValueError("A2V dual suffix requires a non-neutral controlled query temperature")
        if not 0 <= start_block < len(self.transformer_blocks):
            raise ValueError(
                f"A2V dual suffix start block must be in [0, {len(self.transformer_blocks) - 1}], "
                f"got {start_block}"
            )

        state = video.visible_speech_state.to(device=video.x.device).ge(0.5)
        if state.shape != video.x.shape[:2]:
            raise ValueError(
                "visible_speech_state must match video tokens for A2V dual suffix: "
                f"got {tuple(state.shape)}, expected {tuple(video.x.shape[:2])}"
            )
        state_mask = state.unsqueeze(-1)
        controlled_temperature = video.a2v_query_temperature
        speech_gain = video.a2v_residual_gate

        def run_block(
            block: BasicAVTransformerBlock,
            block_video: TransformerArgs,
            block_audio: TransformerArgs,
        ) -> tuple[TransformerArgs, TransformerArgs]:
            return block(
                video=block_video,
                audio=block_audio,
                perturbations=perturbations,
                ref_audio_conditioner=ref_audio_conditioner,
                av_speaker_conditioner=av_speaker_conditioner,
                video_av_speaker_projector=video_av_speaker_projector,
                visible_speech_a2v_conditioner=visible_speech_a2v_conditioner,
            )

        # The prefix must be exactly native: no state temperature and no gain.
        prefix_video = dataclass_replace(
            video,
            a2v_query_temperature=None,
            a2v_residual_gate=None,
        )
        prefix_audio = audio
        for block in self.transformer_blocks[:start_block]:
            prefix_video, prefix_audio = run_block(block, prefix_video, prefix_audio)

        reference_video = dataclass_replace(
            prefix_video,
            a2v_query_temperature=None,
            a2v_residual_gate=speech_gain,
        )
        reference_audio = prefix_audio
        quiet_video = dataclass_replace(
            prefix_video,
            a2v_query_temperature=controlled_temperature,
            a2v_residual_gate=speech_gain,
        )

        for block in self.transformer_blocks[start_block:]:
            reference_video_before = reference_video
            reference_audio_before = reference_audio
            reference_video, reference_audio = run_block(
                block,
                reference_video_before,
                reference_audio_before,
            )

            quiet_input = dataclass_replace(
                quiet_video,
                x=torch.where(state_mask, reference_video_before.x, quiet_video.x),
                a2v_query_temperature=controlled_temperature,
                a2v_residual_gate=speech_gain,
            )
            quiet_candidate, _ = run_block(
                block,
                quiet_input,
                reference_audio_before,
            )
            quiet_video = dataclass_replace(
                quiet_candidate,
                x=torch.where(state_mask, reference_video.x, quiet_candidate.x),
                a2v_query_temperature=controlled_temperature,
                a2v_residual_gate=speech_gain,
            )

        if not getattr(self, "_a2v_dual_suffix_logged", False):
            print(
                "[a2v-dual-suffix] "
                f"start_block={start_block} "
                f"state1={int(state.sum().item())} "
                f"state0={int((~state).sum().item())}"
            )
            self._a2v_dual_suffix_logged = True

        # Reference audio is the only audio state that leaves the suffix.
        return quiet_video, reference_audio

    def _process_output(
        self,
        scale_shift_table: torch.Tensor,
        norm_out: torch.nn.LayerNorm,
        proj_out: torch.nn.Linear,
        x: torch.Tensor,
        embedded_timestep: torch.Tensor,
    ) -> torch.Tensor:
        """Process output for LTXV."""
        # Apply scale-shift modulation
        scale_shift_values = (
            scale_shift_table[None, None].to(device=x.device, dtype=x.dtype) + embedded_timestep[:, :, None]
        )
        shift, scale = scale_shift_values[:, :, 0], scale_shift_values[:, :, 1]

        x = norm_out(x)
        x = x * (1 + scale) + shift
        x = proj_out(x)
        return x

    def forward(
        self, video: Modality | None, audio: Modality | None, perturbations: BatchedPerturbationConfig | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for LTX models.
        Returns:
            Processed output tensors
        """
        if perturbations is None:
            batch_size = video.latent.shape[0] if video is not None else audio.latent.shape[0]
            perturbations = BatchedPerturbationConfig.empty(batch_size)

        if not self.model_type.is_video_enabled() and video is not None:
            raise ValueError("Video is not enabled for this model")
        if not self.model_type.is_audio_enabled() and audio is not None:
            raise ValueError("Audio is not enabled for this model")

        if audio is not None and hasattr(self, "audio_speaker_conditioner"):
            speaker_ids = getattr(audio, "speaker_ids", None)
            if speaker_ids is not None:
                speaker_ids = speaker_ids.to(device=audio.latent.device)
                if speaker_ids.shape[1] != audio.latent.shape[1]:
                    prefix_len = audio.latent.shape[1] - speaker_ids.shape[1]
                    if prefix_len < 0:
                        raise ValueError(
                            "audio speaker_ids length must not exceed audio latent length: "
                            f"got speaker_ids={tuple(speaker_ids.shape)} latent={tuple(audio.latent.shape)}"
                        )
                    speaker_prefix = torch.zeros(
                        speaker_ids.shape[0],
                        prefix_len,
                        device=speaker_ids.device,
                        dtype=speaker_ids.dtype,
                    )
                    speaker_ids = torch.cat([speaker_prefix, speaker_ids], dim=1)
                    audio = dataclass_replace(audio, speaker_ids=speaker_ids)
                conditioned_audio_latent = audio.latent + self.audio_speaker_conditioner(
                    speaker_ids,
                    dtype=audio.latent.dtype,
                )
                audio = dataclass_replace(audio, latent=conditioned_audio_latent)

        if audio is not None and hasattr(self, "audio_ref_conditioner"):
            speaker_ids = getattr(audio, "speaker_ids", None)
            ref_audio_embeds = getattr(audio, "ref_audio_embeds", None)
            ref_audio_tokens = getattr(audio, "ref_audio_tokens", None)
            if speaker_ids is not None and (ref_audio_embeds is not None or ref_audio_tokens is not None):
                ref_audio_available = (
                    None
                    if audio.ref_audio_available is None
                    else audio.ref_audio_available.to(device=audio.latent.device)
                )
                speaker_ids = speaker_ids.to(device=audio.latent.device)
                mode = getattr(self, "audio_ref_conditioning_mode", "additive")
                if mode == "scheduled_speaker_routed_block_token_cross_attn":
                    if ref_audio_tokens is not None:
                        selected_tokens, selected_mask = self.audio_ref_conditioner.select_scheduled_token_memory(
                            speaker_ids,
                            sigmas=audio.sigma,
                            ref_audio_tokens=ref_audio_tokens,
                            ref_audio_token_mask=getattr(audio, "ref_audio_token_mask", None),
                            ref_audio_available=ref_audio_available,
                            dtype=audio.latent.dtype,
                        )
                        audio = dataclass_replace(
                            audio,
                            ref_audio_tokens=selected_tokens,
                            ref_audio_token_mask=selected_mask,
                        )
                elif mode in SPEAKER_ROUTED_REF_MODES:
                    if ref_audio_tokens is not None:
                        selected_tokens, selected_mask = self.audio_ref_conditioner.select_token_memory(
                            speaker_ids,
                            ref_audio_tokens=ref_audio_tokens,
                            ref_audio_token_mask=getattr(audio, "ref_audio_token_mask", None),
                            ref_audio_available=ref_audio_available,
                            dtype=audio.latent.dtype,
                        )
                        audio = dataclass_replace(
                            audio,
                            ref_audio_tokens=selected_tokens,
                            ref_audio_token_mask=selected_mask,
                        )
                elif mode == "token_cross_attn":
                    if ref_audio_tokens is not None:
                        conditioned_audio_latent = audio.latent + self.audio_ref_conditioner.token_memory_delta(
                            audio.latent,
                            speaker_ids,
                            ref_audio_tokens=ref_audio_tokens,
                            ref_audio_token_mask=getattr(audio, "ref_audio_token_mask", None),
                            ref_audio_available=ref_audio_available,
                            dtype=audio.latent.dtype,
                        ) * float(getattr(self, "audio_ref_scale", 1.0))
                        audio = dataclass_replace(audio, latent=conditioned_audio_latent)
                elif mode == "adaln_zero":
                    if ref_audio_embeds is None:
                        raise ValueError("adaln_zero ref audio conditioning requires ref_audio_embeds")
                    ref_audio_embeds = ref_audio_embeds.to(device=audio.latent.device, dtype=audio.latent.dtype)
                    ref_audio_adaln = self.audio_ref_conditioner.adaln_values(
                        speaker_ids,
                        ref_audio_embeds=ref_audio_embeds,
                        ref_audio_available=ref_audio_available,
                        dtype=audio.latent.dtype,
                    )
                    ref_audio_adaln = ref_audio_adaln * float(getattr(self, "audio_ref_scale", 1.0))
                    audio = dataclass_replace(audio, ref_audio_adaln=ref_audio_adaln)
                else:
                    if ref_audio_embeds is None:
                        raise ValueError("additive ref audio conditioning requires ref_audio_embeds")
                    ref_audio_embeds = ref_audio_embeds.to(device=audio.latent.device, dtype=audio.latent.dtype)
                    conditioned_audio_latent = audio.latent + self.audio_ref_conditioner(
                        speaker_ids,
                        ref_audio_embeds=ref_audio_embeds,
                        ref_audio_available=ref_audio_available,
                        dtype=audio.latent.dtype,
                    ) * float(getattr(self, "audio_ref_scale", 1.0))
                    audio = dataclass_replace(audio, latent=conditioned_audio_latent)

        if audio is not None and hasattr(self, "audio_ref_prepend_conditioner"):
            ref_prepend_tokens = getattr(audio, "ref_audio_prepend_tokens", None)
            ref_concat_tokens = getattr(audio, "ref_audio_concat_tokens", None)
            if ref_prepend_tokens is not None:
                ref_prepend_tokens = self.audio_ref_prepend_conditioner(
                    ref_prepend_tokens.to(device=audio.latent.device, dtype=audio.latent.dtype),
                    dtype=audio.latent.dtype,
                )
                audio = dataclass_replace(audio, ref_audio_prepend_tokens=ref_prepend_tokens)
            if ref_concat_tokens is not None:
                if ref_concat_tokens.shape[-1] != self.audio_inner_dim:
                    ref_concat_tokens = self.audio_ref_prepend_conditioner(
                        ref_concat_tokens.to(device=audio.latent.device, dtype=audio.latent.dtype),
                        dtype=audio.latent.dtype,
                    )
                else:
                    ref_concat_tokens = ref_concat_tokens.to(device=audio.latent.device, dtype=audio.latent.dtype)
                audio = dataclass_replace(audio, ref_audio_concat_tokens=ref_concat_tokens)

        audio_cross_modality = video
        if self._a2v_null_capture_active:
            if video is not None:
                raise ValueError("A2V semantic-null K/V capture must run without a video latent forward")
            if self._a2v_null_video_reference is None:
                raise RuntimeError("A2V semantic-null K/V capture is missing its video reference")
            audio_cross_modality = self._a2v_null_video_reference

        video_args = self.video_args_preprocessor.prepare(video, audio) if video is not None else None
        audio_args = self.audio_args_preprocessor.prepare(audio, audio_cross_modality) if audio is not None else None
        # Process transformer blocks
        video_out, audio_out = self._process_transformer_blocks(
            video=video_args,
            audio=audio_args,
            perturbations=perturbations,
        )

        # Process output
        vx = (
            self._process_output(
                self.scale_shift_table, self.norm_out, self.proj_out, video_out.x, video_out.embedded_timestep
            )
            if video_out is not None
            else None
        )
        self._last_audio_target_hidden = None
        if audio_out is not None and audio_out.ref_audio_concat_len > 0:
            target_start = audio_out.ref_audio_concat_len
            self._last_audio_target_hidden = audio_out.x[:, target_start:]
            audio_out = dataclass_replace(
                audio_out,
                x=audio_out.x[:, target_start:],
                timesteps=audio_out.timesteps[:, target_start:],
                embedded_timestep=audio_out.embedded_timestep[:, target_start:],
            )
        elif audio_out is not None:
            self._last_audio_target_hidden = audio_out.x

        ax = (
            self._process_output(
                self.audio_scale_shift_table,
                self.audio_norm_out,
                self.audio_proj_out,
                audio_out.x,
                audio_out.embedded_timestep,
            )
            if audio_out is not None
            else None
        )
        return vx, ax


class VisibleSpeechA2VConditioner(torch.nn.Module):
    """One-channel conditioner for video-query/audio-KV cross-attention.

    A strict binary state is centered to ``{-1, +1}`` and projected into the
    video-query width. This keeps both quiet/off-screen and visible speech as
    active conditions without multiplying or closing the A2V residual.
    """

    def __init__(
        self,
        video_dim: int,
        init_scale: float = 0.0,
    ) -> None:
        super().__init__()
        self.video_dim = video_dim
        self.state_channel = torch.nn.Linear(1, video_dim, bias=False)
        self._init_output(self.state_channel, init_scale)

    @staticmethod
    def _init_output(layer: torch.nn.Linear, init_scale: float) -> None:
        if init_scale == 0.0:
            torch.nn.init.zeros_(layer.weight)
        else:
            torch.nn.init.normal_(layer.weight, mean=0.0, std=init_scale)

    def _centered_state(self, state: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if state.ndim != 2:
            raise ValueError(f"visible speech state must have shape (B, T), got {tuple(state.shape)}")
        state_float = state.to(device=self.state_channel.weight.device, dtype=self.state_channel.weight.dtype)
        if not torch.isfinite(state_float).all():
            raise ValueError("visible speech state must be finite")
        if torch.any((state_float < 0) | (state_float > 1)):
            raise ValueError("visible speech state values must lie in [0, 1]")
        return (2 * state_float - 1).unsqueeze(-1).to(dtype=dtype)

    def modulate_query(self, video_query: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if video_query.shape[:2] != state.shape:
            raise ValueError(
                f"state/query shape mismatch: state={tuple(state.shape)} query={tuple(video_query.shape)}"
            )
        state_channel = self._centered_state(state, video_query.dtype)
        return video_query + self.state_channel(state_channel)

class AudioSpeakerConditioner(torch.nn.Module):
    """Per-audio-token active-speaker embedding in patchified audio latent space."""

    def __init__(
        self,
        num_speakers: int,
        audio_dim: int,
        hidden_dim: int = 128,
        init_scale: float = 0.0,
    ) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(num_speakers, hidden_dim)
        self.proj = torch.nn.Linear(hidden_dim, audio_dim)
        torch.nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        torch.nn.init.zeros_(self.proj.bias)
        if init_scale == 0.0:
            torch.nn.init.zeros_(self.proj.weight)
        else:
            torch.nn.init.normal_(self.proj.weight, mean=0.0, std=init_scale)

    def forward(
        self,
        speaker_ids: torch.Tensor,
        dtype: torch.dtype,
        project: bool = True,
    ) -> torch.Tensor:
        embedding = self.embedding(speaker_ids)
        if not project:
            return embedding.to(dtype=dtype)
        return self.proj(embedding).to(dtype=dtype)


class AudioRefPrependConditioner(torch.nn.Module):
    """Project time-aligned reference mel features to audio self-attention prefix tokens."""

    def __init__(
        self,
        ref_dim: int,
        inner_dim: int,
        hidden_dim: int = 256,
        init_scale: float = 0.0,
    ) -> None:
        super().__init__()
        self.ref_dim = ref_dim
        self.inner_dim = inner_dim
        self.hidden_dim = hidden_dim
        self.net = torch.nn.Sequential(
            torch.nn.LayerNorm(ref_dim),
            torch.nn.Linear(ref_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, inner_dim),
        )
        torch.nn.init.zeros_(self.net[-1].bias)
        if init_scale == 0.0:
            torch.nn.init.zeros_(self.net[-1].weight)
        else:
            torch.nn.init.normal_(self.net[-1].weight, mean=0.0, std=init_scale)

    def forward(self, tokens: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.net(tokens).to(dtype=dtype)


class AudioRefConditioner(torch.nn.Module):
    """Conditioning from per-character ref-audio latents.

    ``additive`` preserves the V1 behaviour: one learned vector is added to the
    input audio latent. ``adaln_zero`` outputs per-token shift/scale/gate values
    for audio transformer blocks. ``token_cross_attn`` lets each audio token
    attend to the active character's ref latent tokens once at the input.
    ``block_token_cross_attn`` reuses selected ref token memories inside every
    audio transformer block. ``speaker_routed_block_token_cross_attn`` is the
    same hard-routed path with V5a naming: each target audio token gathers only
    the active speaker's ref memory, and speaker id 0 gathers the learned null
    sink when no explicit null ref tokens are available. ``attention_bias`` adds
    a simple label-aware logit prior to those allowed memory tokens. All output
    paths are zero-initialized to preserve the base model at step 0.
    """

    def __init__(
        self,
        num_speakers: int,
        ref_dim: int,
        audio_dim: int,
        inner_dim: int,
        hidden_dim: int = 256,
        init_scale: float = 0.0,
        mode: str = "additive",
        attention_bias: float = 0.0,
        mask_schedule: str = "none",
        mask_switch_ratio: float = 0.5,
        late_cross_speaker_bias: float = -6.0,
    ) -> None:
        super().__init__()
        self.num_speakers = num_speakers
        self.mode = mode
        self.attention_bias = float(attention_bias)
        self.mask_schedule = mask_schedule
        self.mask_switch_ratio = float(mask_switch_ratio)
        self.late_cross_speaker_bias = float(late_cross_speaker_bias)
        self.block_memory_scale = 1.0
        self.net = torch.nn.Sequential(
            torch.nn.LayerNorm(ref_dim),
            torch.nn.Linear(ref_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, audio_dim),
        )
        self.adaln_net = torch.nn.Sequential(
            torch.nn.LayerNorm(ref_dim),
            torch.nn.Linear(ref_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, inner_dim * 3),
        )
        self.token_memory = Attention(
            query_dim=audio_dim,
            context_dim=ref_dim,
            heads=4,
            dim_head=32,
        )
        self.block_memory = Attention(
            query_dim=inner_dim,
            context_dim=ref_dim,
            heads=8,
            dim_head=64,
        )
        self.role_embedding = torch.nn.Embedding(num_speakers, ref_dim)
        self.sink_token = torch.nn.Parameter(torch.zeros(1, 1, ref_dim))
        self.gate = torch.nn.Parameter(torch.ones(()))
        torch.nn.init.zeros_(self.net[-1].bias)
        if init_scale == 0.0:
            torch.nn.init.zeros_(self.net[-1].weight)
        else:
            torch.nn.init.normal_(self.net[-1].weight, mean=0.0, std=init_scale)
        torch.nn.init.zeros_(self.adaln_net[-1].weight)
        torch.nn.init.zeros_(self.adaln_net[-1].bias)
        torch.nn.init.normal_(self.role_embedding.weight, mean=0.0, std=0.02)
        torch.nn.init.zeros_(self.token_memory.to_out[0].weight)
        torch.nn.init.zeros_(self.token_memory.to_out[0].bias)
        torch.nn.init.zeros_(self.block_memory.to_out[0].weight)
        torch.nn.init.zeros_(self.block_memory.to_out[0].bias)

    def _select_ref(
        self,
        speaker_ids: torch.Tensor,
        ref_audio_embeds: torch.Tensor,
        ref_audio_available: torch.Tensor | None,
    ) -> torch.Tensor:
        speaker_ids = speaker_ids.clamp(min=0, max=min(self.num_speakers, ref_audio_embeds.shape[1]) - 1)
        gather_idx = speaker_ids[..., None].expand(-1, -1, ref_audio_embeds.shape[-1])
        selected = torch.gather(ref_audio_embeds, dim=1, index=gather_idx)
        if ref_audio_available is not None:
            available = torch.gather(ref_audio_available.bool(), dim=1, index=speaker_ids).to(dtype=selected.dtype)
            selected = selected * available[..., None]
        return selected

    def forward(
        self,
        speaker_ids: torch.Tensor,
        ref_audio_embeds: torch.Tensor,
        ref_audio_available: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        selected = self._select_ref(speaker_ids, ref_audio_embeds, ref_audio_available)
        return (self.gate * self.net(selected)).to(dtype=dtype)

    def adaln_values(
        self,
        speaker_ids: torch.Tensor,
        ref_audio_embeds: torch.Tensor,
        ref_audio_available: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        selected = self._select_ref(speaker_ids, ref_audio_embeds, ref_audio_available)
        return self.adaln_net(selected).to(dtype=dtype)

    def token_memory_delta(
        self,
        audio_latent: torch.Tensor,
        speaker_ids: torch.Tensor,
        ref_audio_tokens: torch.Tensor,
        ref_audio_token_mask: torch.Tensor | None,
        ref_audio_available: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        memory, memory_mask = self.select_token_memory(
            speaker_ids,
            ref_audio_tokens=ref_audio_tokens,
            ref_audio_token_mask=ref_audio_token_mask,
            ref_audio_available=ref_audio_available,
            dtype=dtype,
        )
        bsz, audio_tokens, _ = audio_latent.shape

        query = audio_latent.reshape(bsz * audio_tokens, 1, audio_latent.shape[-1])
        context = memory.reshape(bsz * audio_tokens, memory.shape[2], memory.shape[3])
        mask = torch.where(
            memory_mask.reshape(bsz * audio_tokens, 1, memory.shape[2]),
            torch.full((), self.attention_bias, device=audio_latent.device, dtype=audio_latent.dtype),
            torch.full((), -1e4, device=audio_latent.device, dtype=audio_latent.dtype),
        )
        delta = self.token_memory(query, context=context, mask=mask).reshape(bsz, audio_tokens, -1)
        return (self.gate * delta).to(dtype=dtype)

    def select_token_memory(
        self,
        speaker_ids: torch.Tensor,
        ref_audio_tokens: torch.Tensor,
        ref_audio_token_mask: torch.Tensor | None,
        ref_audio_available: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, audio_tokens = speaker_ids.shape
        ref_audio_tokens = ref_audio_tokens.to(dtype=dtype)
        speaker_ids = speaker_ids.to(device=ref_audio_tokens.device)
        speaker_ids = speaker_ids.clamp(min=0, max=min(self.num_speakers, ref_audio_tokens.shape[1]) - 1)

        role_ids = torch.arange(ref_audio_tokens.shape[1], device=ref_audio_tokens.device)
        role_embeds = self.role_embedding(role_ids).to(dtype=ref_audio_tokens.dtype)
        ref_audio_tokens = ref_audio_tokens + role_embeds[None, :, None, :]

        gather_idx = speaker_ids[..., None, None].expand(-1, -1, ref_audio_tokens.shape[2], ref_audio_tokens.shape[3])
        selected_tokens = torch.gather(ref_audio_tokens, dim=1, index=gather_idx)

        if ref_audio_token_mask is None:
            selected_mask = torch.ones(
                bsz,
                audio_tokens,
                ref_audio_tokens.shape[2],
                device=ref_audio_tokens.device,
                dtype=torch.bool,
            )
        else:
            ref_audio_token_mask = ref_audio_token_mask.to(device=ref_audio_tokens.device).bool()
            mask_idx = speaker_ids[..., None].expand(-1, -1, ref_audio_token_mask.shape[2])
            selected_mask = torch.gather(ref_audio_token_mask, dim=1, index=mask_idx)

        if ref_audio_available is not None:
            available = torch.gather(ref_audio_available.to(device=ref_audio_tokens.device).bool(), dim=1, index=speaker_ids)
            selected_mask = selected_mask & available[..., None]

        has_ref = selected_mask.any(dim=-1, keepdim=True)
        sink = self.sink_token.to(device=ref_audio_tokens.device, dtype=ref_audio_tokens.dtype).expand(
            bsz, audio_tokens, -1, -1
        )
        memory = torch.cat([sink, selected_tokens], dim=2)
        memory_mask = torch.cat([~has_ref, selected_mask], dim=-1)
        return memory.to(dtype=dtype), memory_mask

    def select_scheduled_token_memory(
        self,
        speaker_ids: torch.Tensor,
        sigmas: torch.Tensor,
        ref_audio_tokens: torch.Tensor,
        ref_audio_token_mask: torch.Tensor | None,
        ref_audio_available: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, audio_tokens = speaker_ids.shape
        ref_audio_tokens = ref_audio_tokens.to(dtype=dtype)
        speaker_ids = speaker_ids.to(device=ref_audio_tokens.device)
        speaker_ids = speaker_ids.clamp(min=0, max=min(self.num_speakers, ref_audio_tokens.shape[1]) - 1)

        role_ids = torch.arange(ref_audio_tokens.shape[1], device=ref_audio_tokens.device)
        role_embeds = self.role_embedding(role_ids).to(dtype=ref_audio_tokens.dtype)
        ref_audio_tokens = ref_audio_tokens + role_embeds[None, :, None, :]

        if ref_audio_token_mask is None:
            ref_audio_token_mask = torch.ones(
                ref_audio_tokens.shape[:3],
                device=ref_audio_tokens.device,
                dtype=torch.bool,
            )
        else:
            ref_audio_token_mask = ref_audio_token_mask.to(device=ref_audio_tokens.device).bool()

        if ref_audio_available is not None:
            available = ref_audio_available.to(device=ref_audio_tokens.device).bool()
            ref_audio_token_mask = ref_audio_token_mask & available[..., None]

        flat_tokens = ref_audio_tokens.reshape(bsz, 1, -1, ref_audio_tokens.shape[-1]).expand(
            -1, audio_tokens, -1, -1
        )
        flat_valid = ref_audio_token_mask.reshape(bsz, 1, -1).expand(-1, audio_tokens, -1)

        roles = role_ids.reshape(1, 1, -1, 1).expand(
            bsz, audio_tokens, -1, ref_audio_tokens.shape[2]
        ).reshape(bsz, audio_tokens, -1)
        same_speaker = roles == speaker_ids[..., None]

        hard_block = torch.full((), -1e4, device=ref_audio_tokens.device, dtype=ref_audio_tokens.dtype)
        same_bias = torch.full(
            (),
            self.attention_bias,
            device=ref_audio_tokens.device,
            dtype=ref_audio_tokens.dtype,
        )
        late_cross_bias = torch.full(
            (),
            self.late_cross_speaker_bias,
            device=ref_audio_tokens.device,
            dtype=ref_audio_tokens.dtype,
        )
        early_mask = torch.where(flat_valid & same_speaker, same_bias, hard_block)
        late_mask = torch.where(
            flat_valid,
            torch.where(same_speaker, same_bias, late_cross_bias),
            hard_block,
        )

        if self.mask_schedule == "early-hard-late-soft":
            threshold = 1.0 - self.mask_switch_ratio
            late = (sigmas.to(device=ref_audio_tokens.device).reshape(bsz, 1, 1) < threshold)
            flat_mask = torch.where(late, late_mask, early_mask)
        else:
            flat_mask = early_mask

        sink = self.sink_token.to(device=ref_audio_tokens.device, dtype=ref_audio_tokens.dtype).expand(
            bsz, audio_tokens, -1, -1
        )
        sink_mask = torch.zeros(bsz, audio_tokens, 1, device=ref_audio_tokens.device, dtype=ref_audio_tokens.dtype)
        memory = torch.cat([sink, flat_tokens], dim=2)
        memory_mask = torch.cat([sink_mask, flat_mask], dim=-1)
        return memory.to(dtype=dtype), memory_mask.to(dtype=dtype)

    def block_memory_delta(
        self,
        audio_hidden: torch.Tensor,
        ref_audio_tokens: torch.Tensor,
        ref_audio_token_mask: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        bsz, audio_tokens, _ = audio_hidden.shape
        ref_audio_tokens = ref_audio_tokens.to(device=audio_hidden.device, dtype=audio_hidden.dtype)
        ref_audio_token_mask = ref_audio_token_mask.to(device=audio_hidden.device)

        query = audio_hidden.reshape(bsz * audio_tokens, 1, audio_hidden.shape[-1])
        context = ref_audio_tokens.reshape(bsz * audio_tokens, ref_audio_tokens.shape[2], ref_audio_tokens.shape[3])
        ref_audio_token_mask = ref_audio_token_mask.reshape(bsz * audio_tokens, 1, ref_audio_tokens.shape[2])
        if ref_audio_token_mask.dtype == torch.bool:
            mask = torch.where(
                ref_audio_token_mask,
                torch.full((), self.attention_bias, device=audio_hidden.device, dtype=audio_hidden.dtype),
                torch.full((), -1e4, device=audio_hidden.device, dtype=audio_hidden.dtype),
            )
        else:
            mask = ref_audio_token_mask.to(device=audio_hidden.device, dtype=audio_hidden.dtype)
        delta = self.block_memory(query, context=context, mask=mask).reshape(bsz, audio_tokens, -1)
        return (self.gate * float(self.block_memory_scale) * delta).to(dtype=dtype)


class LegacyX0Model(torch.nn.Module):
    """
    Legacy X0 model implementation.
    Returns fully denoised output based on the velocities produced by the base model.
    """

    def __init__(self, velocity_model: LTXModel):
        super().__init__()
        self.velocity_model = velocity_model

    def forward(
        self,
        video: Modality | None,
        audio: Modality | None,
        perturbations: BatchedPerturbationConfig,
        sigma: float,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """
        Denoise the video and audio according to the sigma.
        Returns:
            Denoised video and audio
        """
        vx, ax = self.velocity_model(video, audio, perturbations)
        denoised_video = to_denoised(video.latent, vx, sigma) if vx is not None else None
        denoised_audio = to_denoised(audio.latent, ax, sigma) if ax is not None else None
        return denoised_video, denoised_audio


class X0Model(torch.nn.Module):
    """
    X0 model implementation.
    Returns fully denoised outputs based on the velocities produced by the base model.
    Applies scaled denoising to the video and audio according to the timesteps = sigma * denoising_mask.
    """

    def __init__(self, velocity_model: LTXModel):
        super().__init__()
        self.velocity_model = velocity_model

    def forward(
        self,
        video: Modality | None,
        audio: Modality | None,
        perturbations: BatchedPerturbationConfig,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """
        Denoise the video and audio according to the sigma.
        Returns:
            Denoised video and audio
        """
        vx, ax = self.velocity_model(video, audio, perturbations)
        denoised_video = to_denoised(video.latent, vx, video.timesteps) if vx is not None else None
        denoised_audio = to_denoised(audio.latent, ax, audio.timesteps) if ax is not None else None
        return denoised_video, denoised_audio
