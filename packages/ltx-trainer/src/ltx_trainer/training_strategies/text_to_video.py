# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
"""Text-to-video training strategy.
This strategy implements standard text-to-video generation training where:
- Only target latents are used (no reference videos)
- Standard noise application and loss computation
- Supports first frame conditioning
- Optionally supports joint audio-video training
- Optionally supports shot-aware sparse attention (use_shot_sparse_attention=True)
"""

from typing import Any, Literal

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import Tensor

from ltx_core.model.transformer.modality import Modality
from ltx_trainer import logger
from ltx_trainer.audio_speaker_conditioning import build_batched_active_speaker_ids
from ltx_trainer.shot_attention import (
    audio_shot_boundaries,
    build_av_cross_attn_mask,
    build_causalcine_teacher_forcing_self_attn_mask,
    build_cross_attn_mask_from_batch,
    build_holocine_first_frame_self_attn_mask,
    build_shifted_pair_cross_attn_mask,
    build_shot_self_attn_mask,
    duplicate_causalcine_text_cross_attn_mask,
    split_token_boundaries_into_chunks,
    video_shot_boundaries,
)
from ltx_trainer.timestep_samplers import TimestepSampler
from ltx_trainer.training_strategies.base_strategy import (
    DEFAULT_FPS,
    ModelInputs,
    TrainingStrategy,
    TrainingStrategyConfigBase,
)
from ltx_trainer.visible_speaker_conditioning import (
    VISIBLE_ROLE_CHANNELS,
    build_active_visible_speaker_conditioning,
    build_visible_role_mask,
    visible_speech_state_from_ids,
)


class TextToVideoConfig(TrainingStrategyConfigBase):
    """Configuration for text-to-video training strategy."""

    name: Literal["text_to_video"] = "text_to_video"

    first_frame_conditioning_p: float = Field(
        default=0.1,
        description="Probability of conditioning on the first frame during training",
        ge=0.0,
        le=1.0,
    )

    with_audio: bool = Field(
        default=False,
        description="Whether to include audio in training (joint audio-video generation)",
    )

    audio_latents_dir: str = Field(
        default="audio_latents",
        description="Directory name for audio latents when with_audio is True",
    )

    use_audio_text_local_only_embeddings: bool = Field(
        default=False,
        description=(
            "Use a separate precomputed text embedding source for the audio branch. "
            "This is intended for ref-audio training where audio should see only "
            "local speech/sound text encoded in an independent Gemma pass."
        ),
    )

    audio_text_conditions_dir: str = Field(
        default="conditions_audio_local_only",
        description="Directory name for audio-local-only segmented text embeddings.",
    )

    use_audio_ref_mel_conditioning: bool = Field(
        default=False,
        description="Use Audio-Omni-style masked reference mel tokens as audio self-attention KV prefix.",
    )

    audio_ref_mels_dir: str = Field(
        default="audio_ref_mels",
        description="Directory name for precomputed masked reference mel token files.",
    )

    audio_ref_mel_feature_dim: int = Field(
        default=100,
        description=(
            "Feature dimension of audio_ref_mels['tokens']. Use 100 for raw log-mel tokens, "
            "or audio_latent_channels * audio_latent_frequency_bins when the ref tokens come "
            "from the frozen LTX audio encoder."
        ),
        gt=0,
    )

    audio_ref_mel_init_scale: float = Field(
        default=0.0,
        description=(
            "Initial std for the final projection of the ref-mel conditioner. "
            "The default zero-init preserves existing behavior; small non-zero values "
            "make overfit/debug runs test whether the ref branch is being starved."
        ),
        ge=0.0,
    )

    audio_ref_mel_conditioning_mode: Literal["prepend", "concat_hidden", "concat_hidden_dense"] = Field(
        default="prepend",
        description=(
            "How audio_ref_mels are injected. 'prepend' uses the self-attention KV prefix path; "
            "'concat_hidden' prepends time-aligned clean projected ref tokens to the audio hidden sequence; "
            "'concat_hidden_dense' compacts routed visible ref tokens before prepending."
        ),
    )

    use_audio_ref_mel_loss_mask: bool = Field(
        default=True,
        description="When audio_ref_mels provide masks, restrict the audio loss according to audio_ref_mel_loss_mask_mode.",
    )

    audio_ref_mel_loss_mask_mode: Literal["hidden", "speech", "character1", "all"] = Field(
        default="speech",
        description=(
            "Audio loss region when use_audio_ref_mel_loss_mask=True. "
            "'hidden' uses ref_mels['loss_mask'] and supervises only randomly hidden speech tokens; "
            "'speech' supervises all target speech tokens from speaker_ids > 0; "
            "'character1' supervises only target character1 speech tokens; "
            "'all' supervises every audio token."
        ),
    )

    audio_ref_mel_routing: Literal["none", "character1", "same_speaker"] = Field(
        default="none",
        description="Optional per-query routing for reference mel prefix attention. "
                    "'character1' lets only character1 target tokens attend character1 visible ref mel; "
                    "'same_speaker' routes each character to the same character ref mel.",
    )

    audio_ref_mel_mask_min_ratio: float = Field(
        default=0.0,
        description="Minimum fraction of routed reference mel tokens to hide during training.",
        ge=0.0,
        le=1.0,
    )

    audio_ref_mel_mask_max_ratio: float = Field(
        default=0.0,
        description="Maximum fraction of routed reference mel tokens to hide during training.",
        ge=0.0,
        le=1.0,
    )

    audio_ref_mel_min_visible_tokens: int = Field(
        default=0,
        description=(
            "Minimum number of visible routed ref-mel tokens required to enable reference conditioning. "
            "Samples below this threshold run without reference conditioning."
        ),
        ge=0,
    )

    audio_ref_mel_max_visible_tokens: int = Field(
        default=0,
        description=(
            "Maximum number of routed ref-mel tokens to keep after the minimum-visible gate. "
            "0 keeps all routed visible tokens."
        ),
        ge=0,
    )

    audio_ref_mel_contrastive_loss_weight: float = Field(
        default=0.0,
        description=(
            "Optional auxiliary loss that aligns pooled predicted-clean target audio latents "
            "with pooled visible reference audio latents using in-batch contrastive learning."
        ),
        ge=0.0,
    )

    audio_ref_mel_contrastive_temperature: float = Field(
        default=0.07,
        description="Temperature for the optional audio ref-mel contrastive loss.",
        gt=0.0,
    )

    use_shot_sparse_attention: bool = Field(
        default=False,
        description="Master switch: enables both sparse self-attention and sparse cross-attention.",
    )

    use_sparse_self_attention: bool = Field(
        default=False,
        description="Block-diagonal self-attention: tokens in different shots/segments cannot attend to each other.",
    )

    use_video_sparse_self_attention: bool | None = Field(
        default=None,
        description="Optional video-only override for sparse self-attention. "
                    "None falls back to use_sparse_self_attention.",
    )

    use_video_first_frame_summary_attention: bool = Field(
        default=False,
        description=(
            "Use HoloCine-style video self-attention: each shot attends to all of its local tokens "
            "plus every shot's first latent-frame spatial K/V tokens."
        ),
    )

    video_first_frame_summary_attention_mode: Literal["bidirectional", "causal"] = Field(
        default="bidirectional",
        description=(
            "Summary-bank direction when use_video_first_frame_summary_attention is enabled. "
            "causal exposes only the current and preceding shots' first-frame spatial K/V."
        ),
    )

    video_first_frame_summary_previous_window_frames: int = Field(
        default=0,
        ge=0,
        description=(
            "Number of latent video frames immediately before each shot boundary that remain "
            "visible when first-frame summary attention is enabled. Zero preserves summary-only behavior."
        ),
    )

    use_video_causalcine_teacher_forcing: bool = Field(
        default=False,
        description=(
            "Use CausalCine Stage-1 2N clean/noisy parallel teacher-forcing packing "
            "for the video branch. This mode is video-only and computes loss only "
            "on the noisy half."
        ),
    )

    video_causalcine_chunk_size: int = Field(
        default=3,
        ge=1,
        description=(
            "Maximum latent video frames per causal chunk. Chunks are shortened as "
            "needed so they never cross a declared shot boundary."
        ),
    )

    use_audio_sparse_self_attention: bool | None = Field(
        default=None,
        description="Optional audio-only override for sparse self-attention. "
                    "None falls back to use_sparse_self_attention.",
    )

    use_sparse_cross_attention: bool = Field(
        default=False,
        description="Per-shot/per-segment cross-attention: each shot only attends to its own local text tokens.",
    )

    use_av_mask_cross_attention: bool = Field(
        default=False,
        description="Temporal-overlap mask for audio-video cross-attention: each video shot only attends to "
                    "audio segments that overlap with it in time, and vice versa.",
    )

    av_cross_attn_mask_schedule: Literal["constant", "early-mask-late-full"] = Field(
        default="constant",
        description="Training-time audio-video cross-attention mask schedule. "
                    "constant keeps the temporal-overlap AV mask for every sampled sigma. "
                    "early-mask-late-full uses the AV mask for high-sigma samples and full AV attention for low-sigma.",
    )

    av_cross_attn_mask_switch_ratio: float = Field(
        default=0.5,
        description="Approximate fraction of the denoising trajectory treated as the early AV-masked phase. "
                    "For training, sampled sigmas >= (1 - ratio) use the AV mask; lower sigmas use full AV attention.",
        ge=0.0,
        le=1.0,
    )

    skip_av_cross_attention: bool = Field(
        default=False,
        description="Skip audio-video cross-attention entirely during training. "
                    "When True, both audio-to-video and video-to-audio cross-attention "
                    "layers are bypassed. Audio and video still process independently "
                    "through their own self-attention and text cross-attention.",
    )

    video_loss_weight: float = Field(
        default=1.0,
        description="Weight for video loss. Set to 0 to train audio only.",
        ge=0.0,
    )

    audio_loss_weight: float = Field(
        default=1.0,
        description="Weight for audio loss. Set to 0 to train video only.",
        ge=0.0,
    )

    use_audio_speaker_conditioning: bool = Field(
        default=False,
        description="Add per-audio-token active speaker ids to the audio Modality. "
                    "Requires transformer audio_speaker_conditioner to be enabled.",
    )

    use_audio_av_speaker_conditioning: bool = Field(
        default=False,
        description="Add per-audio-token active speaker ids to audio K/V for video-query cross-attention only.",
    )

    use_video_av_visible_speaker_conditioning: bool = Field(
        default=False,
        description=(
            "Add the active-speaker/shot-visible-role intersection to video queries in A2V attention, "
            "and close the A2V residual gate only during off-screen speech."
        ),
    )

    use_video_av_visible_speech_gate: bool = Field(
        default=False,
        description=(
            "Gate the A2V residual using the active-speaker/shot-visible-role intersection, "
            "without adding role embeddings to audio or video tokens."
        ),
    )
    use_video_av_visible_speech_conditioning: bool = Field(
        default=False,
        description=(
            "Condition A2V video queries and residuals on a binary visible-speech state. "
            "Both zero (quiet/offscreen) and one (visible speech) are active learned conditions."
        ),
    )


    use_video_av_visible_role_set_conditioning: bool = Field(
        default=False,
        description=(
            "Add a four-channel shot-visible character multi-hot to video queries in A2V attention. "
            "Audio K/V use the independently timed active-speaker condition."
        ),
    )

    visible_roles_metadata_path: str | None = Field(
        default=None,
        description=(
            "JSON sidecar containing sample ids, shot ids, and visible character roles. "
            "Required by video-side A2V role-conditioning or visible-speech gating."
        ),
    )

    max_audio_speakers: int = Field(
        default=8,
        description="Maximum character id supported by active speaker conditioning. "
                    "0 is reserved for none/no-speech.",
        ge=1,
    )

    use_audio_ref_conditioning: bool = Field(
        default=False,
        description="Use pooled per-character ref-audio latents for audio conditioning.",
    )

    audio_ref_conditioning_mode: Literal[
        "additive",
        "adaln_zero",
        "token_cross_attn",
        "block_token_cross_attn",
        "speaker_routed_block_token_cross_attn",
        "scheduled_speaker_routed_block_token_cross_attn",
    ] = Field(
        default="additive",
        description="Ref audio conditioning mode. 'additive' is V1; 'adaln_zero' modulates audio FFNs; "
                    "'token_cross_attn' lets audio tokens attend active-character ref memories once at input; "
                    "'block_token_cross_attn' applies ref cross-attn in each audio transformer block; "
                    "'speaker_routed_block_token_cross_attn' is the V5a hard speaker-routed alias; "
                    "'scheduled_speaker_routed_block_token_cross_attn' keeps early hard routing and "
                    "uses late soft cross-speaker ref blocking.",
    )

    ref_audio_metadata_path: str | None = Field(
        default=None,
        description="Path to ref_audio_metadata.jsonl produced by collect_ref_audio.py.",
    )

    ref_audio_dropout: float = Field(
        default=0.25,
        description="Probability of dropping available character refs during training for text fallback.",
        ge=0.0,
        le=1.0,
    )

    audio_ref_attention_bias: float = Field(
        default=0.0,
        description="Additive logit bias for allowed speaker-routed ref attention tokens. "
                    "0 preserves V5a hard routing; positive values strengthen identity binding.",
    )

    audio_ref_mask_schedule: Literal["none", "early-hard-late-soft"] = Field(
        default="none",
        description="Optional ref-token attention mask schedule for scheduled speaker-routed ref memory.",
    )

    audio_ref_mask_switch_ratio: float = Field(
        default=0.5,
        description="Fraction of denoising trajectory using hard same-speaker ref routing.",
        ge=0.0,
        le=1.0,
    )

    audio_ref_late_cross_speaker_bias: float = Field(
        default=-6.0,
        description="Late-denoise additive mask value for valid non-active-speaker ref tokens.",
    )

    ref_condition_full_p: float = Field(
        default=0.0,
        description="For has-ref samples, probability of keeping both text voice/global audio condition and ref audio.",
        ge=0.0,
        le=1.0,
    )

    ref_condition_ref_forced_p: float = Field(
        default=0.0,
        description="For has-ref samples, probability of dropping audio-branch vision/global voice text while keeping ref audio.",
        ge=0.0,
        le=1.0,
    )

    ref_condition_text_fallback_p: float = Field(
        default=0.0,
        description="For has-ref samples, probability of dropping ref audio while keeping text condition.",
        ge=0.0,
        le=1.0,
    )

    max_ref_audio_tokens: int = Field(
        default=64,
        description="Fixed number of ref audio latent tokens retained per character for token_cross_attn.",
        ge=1,
    )

    enable_shifted_pair_head_mask: bool = Field(
        default=False,
        description="Enable per-head shifted-pair mask for audio text cross-attention. "
                    "When enabled, audio cross-attention heads are split into even-pair "
                    "and shifted-pair groups so every adjacent segment boundary is "
                    "covered by at least one head group, mitigating tail-swallowing.",
    )

    shifted_pair_head_ratio: float = Field(
        default=0.5,
        description="Ratio of even-pair heads vs shifted-pair heads. "
                    "0.5 = 50% even-pair, 50% shifted-pair.",
        ge=0.0,
        le=1.0,
    )

    keep_current_only_heads: bool = Field(
        default=False,
        description="When enabled, split heads into three groups: current-only (50%), "
                    "even-pair (25%), shifted-pair (25%). Current-only heads use the "
                    "original A_i -> T_i hard mask for ablation.",
    )

    full_attention_heads: bool = Field(
        default=False,
        description="When enabled, split heads into three groups: full-attention (50%), "
                    "even-pair (25%), shifted-pair (25%). Full-attention heads have no "
                    "mask, preserving the pre-trained attention pattern for audio quality. "
                    "Mutually exclusive with keep_current_only_heads.",
    )

    full_attention_paired_mask: bool = Field(
        default=False,
        description="Controls the non-full-attention heads when full_attention_heads=True. "
                    "False (default): remaining 50% use single hard mask (A_i -> T_i). "
                    "True: remaining 50% split into even-pair (25%) + shifted-pair (25%).",
    )

    shifted_pair_num_heads: int = Field(
        default=32,
        description="Number of attention heads for audio text cross-attention. "
                    "Must match the model's audio_num_attention_heads.",
    )

    cross_attn_mask_value: float = Field(
        default=-1e4,
        description="Additive bias for blocked positions in cross-attention masks. "
                    "-1e4 = hard block (default); -3 to -5 = soft mask that allows "
                    "weak attention to out-of-segment text for quality preservation.",
    )

    cross_attn_mask_schedule: Literal["constant", "early-mask-late-full"] = Field(
        default="constant",
        description="Training-time text cross-attention mask schedule. "
                    "constant uses the same mask for every sampled sigma. "
                    "early-mask-late-full uses the mask for high-sigma samples "
                    "and full text attention for low-sigma samples.",
    )

    cross_attn_mask_switch_ratio: float = Field(
        default=0.5,
        description="Approximate fraction of the denoising trajectory treated as the early masked phase. "
                    "For training, sampled sigmas >= (1 - ratio) use the mask; lower sigmas use full attention.",
        ge=0.0,
        le=1.0,
    )

    audio_self_attn_mask_schedule: Literal["constant", "early-sparse-late-full"] = Field(
        default="constant",
        description="Training-time audio self-attention mask schedule. "
                    "constant keeps segment-sparse self-attention whenever enabled. "
                    "early-sparse-late-full uses segment-sparse self-attention for high-sigma samples "
                    "and full audio self-attention for low-sigma samples.",
    )

    audio_self_attn_mask_switch_ratio: float = Field(
        default=0.5,
        description="Approximate fraction of the denoising trajectory treated as the early audio sparse-self phase. "
                    "For training, sampled sigmas >= (1 - ratio) use sparse self-attention; lower sigmas use full.",
        ge=0.0,
        le=1.0,
    )


class TextToVideoStrategy(TrainingStrategy):
    """Text-to-video training strategy.
    This strategy implements regular video generation training where:
    - Only target latents are used (no reference videos)
    - Standard noise application and loss computation
    - Supports first frame conditioning
    - Optionally supports joint audio-video training when with_audio=True
    """

    config: TextToVideoConfig

    def __init__(self, config: TextToVideoConfig):
        """Initialize strategy with configuration.
        Args:
            config: Text-to-video configuration
        """
        super().__init__(config)
        if config.use_video_av_visible_speech_conditioning:
            incompatible = (
                config.use_video_av_visible_speech_gate
                or config.use_video_av_visible_speaker_conditioning
                or config.use_video_av_visible_role_set_conditioning
            )
            if incompatible:
                raise ValueError(
                    "State-conditioned A2V cannot be combined with another video A2V routing mode"
                )
            if not config.with_audio:
                raise ValueError("State-conditioned A2V requires with_audio=True")
            if config.skip_av_cross_attention:
                raise ValueError("State-conditioned A2V requires AV cross-attention to be enabled")
            if not config.visible_roles_metadata_path:
                raise ValueError(
                    "use_video_av_visible_speech_conditioning=True requires visible_roles_metadata_path"
                )
        if config.use_video_av_visible_speech_gate:
            if config.use_video_av_visible_speaker_conditioning:
                raise ValueError(
                    "Visible-speech gating cannot be combined with visible-speaker conditioning"
                )
            if config.use_video_av_visible_role_set_conditioning:
                raise ValueError(
                    "Visible-speech gating cannot be combined with visible role-set conditioning"
                )
            if not config.with_audio:
                raise ValueError("Visible-speech A2V gating requires with_audio=True")
            if config.skip_av_cross_attention:
                raise ValueError("Visible-speech gating requires AV cross-attention to be enabled")
            if not config.visible_roles_metadata_path:
                raise ValueError("use_video_av_visible_speech_gate=True requires visible_roles_metadata_path")
        if config.use_video_av_visible_speaker_conditioning:
            if not config.with_audio:
                raise ValueError("Video visible-speaker A2V conditioning requires with_audio=True")
            if not config.use_audio_av_speaker_conditioning:
                raise ValueError(
                    "Video visible-speaker A2V conditioning requires shared audio AV speaker conditioning"
                )
            if config.skip_av_cross_attention:
                raise ValueError("Video visible-speaker conditioning requires AV cross-attention to be enabled")
            if not config.visible_roles_metadata_path:
                raise ValueError(
                    "use_video_av_visible_speaker_conditioning=True requires visible_roles_metadata_path"
                )
        if config.use_video_av_visible_role_set_conditioning:
            if config.use_video_av_visible_speaker_conditioning or config.use_video_av_visible_speech_gate:
                raise ValueError(
                    "Visible role-set conditioning cannot be combined with another video A2V routing mode"
                )
            if not config.with_audio:
                raise ValueError("Video visible role-set A2V conditioning requires with_audio=True")
            if not config.use_audio_av_speaker_conditioning:
                raise ValueError(
                    "Video visible role-set A2V conditioning requires audio AV speaker conditioning"
                )
            if config.skip_av_cross_attention:
                raise ValueError("Video visible role-set conditioning requires AV cross-attention to be enabled")
            if not config.visible_roles_metadata_path:
                raise ValueError(
                    "use_video_av_visible_role_set_conditioning=True requires visible_roles_metadata_path"
                )
            if config.max_audio_speakers != VISIBLE_ROLE_CHANNELS:
                raise ValueError(
                    f"Video visible role-set conditioning requires max_audio_speakers={VISIBLE_ROLE_CHANNELS}"
                )

    @property
    def requires_audio(self) -> bool:
        """Whether this training strategy requires audio components."""
        return self.config.with_audio

    def get_data_sources(self) -> list[str] | dict[str, str]:
        """
        Text-to-video training requires latents and text conditions.
        When with_audio is True, also requires audio latents.
        """
        sources = {
            "latents": "latents",
            "conditions": "conditions",
        }

        if self.config.with_audio:
            sources[self.config.audio_latents_dir] = "audio_latents"
            if self.config.use_audio_text_local_only_embeddings:
                sources[self.config.audio_text_conditions_dir] = "audio_text_conditions"
            if self.config.use_audio_ref_mel_conditioning:
                sources[self.config.audio_ref_mels_dir] = "audio_ref_mels"

        return sources

    def prepare_training_inputs(
        self,
        batch: dict[str, Any],
        timestep_sampler: TimestepSampler,
    ) -> ModelInputs:
        """Prepare inputs for text-to-video training."""
        # Get pre-encoded latents - dataset provides uniform non-patchified format [B, C, F, H, W]
        latents = batch["latents"]
        video_latents = latents["latents"]

        # Get video dimensions (assume same for all batch elements)
        num_frames = latents["num_frames"][0].item()
        height = latents["height"][0].item()
        width = latents["width"][0].item()

        # Handle FPS with backward compatibility
        fps = latents.get("fps", None)
        if fps is not None and not torch.all(fps == fps[0]):
            logger.warning(
                f"Different FPS values found in the batch. Found: {fps.tolist()}, using the first one: {fps[0].item()}"
            )
        fps = fps[0].item() if fps is not None else DEFAULT_FPS

        # Get text embeddings (already processed by embedding connectors in trainer)
        conditions = batch["conditions"]
        video_prompt_embeds = conditions["video_prompt_embeds"]
        audio_prompt_embeds = conditions["audio_prompt_embeds"]
        prompt_attention_mask = conditions["prompt_attention_mask"]
        audio_prompt_attention_mask = conditions.get("audio_prompt_attention_mask", prompt_attention_mask)

        batch_size = video_latents.shape[0]
        device = video_latents.device
        dtype = video_latents.dtype

        skip_video = self.config.video_loss_weight == 0 and self.config.with_audio
        use_causalcine_teacher_forcing = self.config.use_video_causalcine_teacher_forcing
        if use_causalcine_teacher_forcing:
            if self.config.with_audio:
                raise ValueError(
                    "CausalCine Stage-1 teacher forcing currently supports video-only training"
                )
            if self.config.first_frame_conditioning_p != 0:
                raise ValueError(
                    "CausalCine Stage-1 teacher forcing requires first_frame_conditioning_p=0"
                )
            if self.config.use_video_first_frame_summary_attention:
                raise ValueError(
                    "CausalCine Stage-1 teacher forcing and first-frame summary attention "
                    "are mutually exclusive"
                )

        # Sample sigmas — always needed (audio uses the same sigmas).
        # Patchify video latents only for sigma sampling (seq_length determines shift).
        video_latents_patchified = self._video_patchifier.patchify(video_latents)
        sigmas = timestep_sampler.sample_for(video_latents_patchified)
        video_seq_len = video_latents_patchified.shape[1]

        if skip_video:
            video_modality = None
            video_targets = None
            video_loss_mask = None
            del video_latents_patchified
        else:
            video_latents = video_latents_patchified
            del video_latents_patchified

            # Create conditioning mask (first frame conditioning)
            if use_causalcine_teacher_forcing:
                video_conditioning_mask = torch.zeros(
                    batch_size,
                    video_seq_len,
                    dtype=torch.bool,
                    device=device,
                )
            else:
                video_conditioning_mask = self._create_first_frame_conditioning_mask(
                    batch_size=batch_size,
                    sequence_length=video_seq_len,
                    height=height,
                    width=width,
                    device=device,
                    first_frame_conditioning_p=self.config.first_frame_conditioning_p,
                )

            # Sample noise and apply
            video_noise = torch.randn_like(video_latents)
            sigmas_expanded = sigmas.view(-1, 1, 1)
            noisy_video = (1 - sigmas_expanded) * video_latents + sigmas_expanded * video_noise

            # For conditioning tokens, use clean latents
            conditioning_mask_expanded = video_conditioning_mask.unsqueeze(-1)
            noisy_video = torch.where(conditioning_mask_expanded, video_latents, noisy_video)

            # Compute video targets (velocity prediction)
            video_targets = video_noise - video_latents

            # Create per-token timesteps
            video_timesteps = self._create_per_token_timesteps(video_conditioning_mask, sigmas.squeeze())

            # Generate video positions
            video_positions = self._get_video_positions(
                num_frames=num_frames,
                height=height,
                width=width,
                batch_size=batch_size,
                fps=fps,
                device=device,
                dtype=dtype,
            )

            # ── Shot-aware sparse attention masks ────────────────────────────
            video_self_attn_mask: Tensor | None = None
            video_context_mask: Tensor | None = prompt_attention_mask

            do_sparse_self = self.config.use_shot_sparse_attention or self._use_video_sparse_self_attention()
            do_sparse_cross = self.config.use_shot_sparse_attention or self.config.use_sparse_cross_attention
            do_av_mask = self.config.use_av_mask_cross_attention

            v_bounds: list[tuple[int, int]] | None = None

            if (
                do_sparse_self
                or self.config.use_video_first_frame_summary_attention
                or use_causalcine_teacher_forcing
                or do_sparse_cross
                or do_av_mask
            ):
                shot_cut_frames: list[int] = batch.get("shot_cut_frames", [[]])[0]
                if isinstance(shot_cut_frames, Tensor):
                    shot_cut_frames = shot_cut_frames.tolist()

                v_bounds = video_shot_boundaries(shot_cut_frames, num_frames, height, width)

                if not use_causalcine_teacher_forcing and len(v_bounds) > 1 and (
                    do_sparse_self or self.config.use_video_first_frame_summary_attention
                ):
                    if self.config.use_video_first_frame_summary_attention:
                        v_sa_mask_2d = build_holocine_first_frame_self_attn_mask(
                            boundaries=v_bounds,
                            total_seq_len=video_seq_len,
                            tokens_per_frame=height * width,
                            device=device,
                            dtype=dtype,
                            causal=self.config.video_first_frame_summary_attention_mode == "causal",
                            previous_window_frames=(
                                self.config.video_first_frame_summary_previous_window_frames
                            ),
                        )
                    else:
                        v_sa_mask_2d = build_shot_self_attn_mask(
                            v_bounds, video_seq_len, device=device, dtype=dtype
                        )
                    video_self_attn_mask = v_sa_mask_2d.unsqueeze(0).expand(batch_size, -1, -1)

                if do_sparse_cross and "text_global_range" in batch and "text_shot_ranges" in batch:
                    T_text = video_prompt_embeds.shape[1]
                    g_range = batch["text_global_range"][0].tolist()
                    s_ranges_raw = batch["text_shot_ranges"][0].tolist()
                    text_shot_ranges = [
                        (int(s), int(e))
                        for s, e in s_ranges_raw
                        if s >= 0 and e >= 0
                    ]
                    text_total_valid = (
                        int(batch["text_total_valid"][0])
                        if "text_total_valid" in batch
                        else None
                    )
                    video_context_mask = build_cross_attn_mask_from_batch(
                        shot_boundaries=v_bounds,
                        text_global_start=int(g_range[0]),
                        text_global_end=int(g_range[1]),
                        text_shot_ranges=text_shot_ranges,
                        T_query=video_seq_len,
                        T_text=T_text,
                        batch_size=batch_size,
                        device=device,
                        dtype=dtype,
                        text_total_valid=text_total_valid,
                    )

            if use_causalcine_teacher_forcing:
                if v_bounds is None:
                    raise RuntimeError("CausalCine Stage-1 requires video shot boundaries")

                tokens_per_frame = height * width
                chunk_boundaries = split_token_boundaries_into_chunks(
                    boundaries=v_bounds,
                    tokens_per_chunk=(
                        self.config.video_causalcine_chunk_size * tokens_per_frame
                    ),
                )
                v_sa_mask_2d = build_causalcine_teacher_forcing_self_attn_mask(
                    chunk_boundaries=chunk_boundaries,
                    single_sequence_length=video_seq_len,
                    device=device,
                    dtype=dtype,
                )
                video_self_attn_mask = v_sa_mask_2d.unsqueeze(0).expand(
                    batch_size, -1, -1
                )

                clean_video = video_latents
                noisy_video = torch.cat([clean_video, noisy_video], dim=1)
                video_targets = torch.cat(
                    [torch.zeros_like(video_targets), video_targets],
                    dim=1,
                )
                video_timesteps = torch.cat(
                    [torch.zeros_like(video_timesteps), video_timesteps],
                    dim=1,
                )
                video_positions = torch.cat(
                    [video_positions, video_positions],
                    dim=2,
                )
                video_context_mask = duplicate_causalcine_text_cross_attn_mask(
                    video_context_mask,
                    single_sequence_length=video_seq_len,
                )
                video_loss_mask = torch.cat(
                    [
                        torch.zeros_like(video_conditioning_mask),
                        torch.ones_like(video_conditioning_mask),
                    ],
                    dim=1,
                )
            else:
                video_loss_mask = ~video_conditioning_mask

            visible_speaker_ids: Tensor | None = None
            visible_role_mask: Tensor | None = None
            a2v_residual_gate: Tensor | None = None
            visible_speech_state: Tensor | None = None
            if (
                self.config.use_video_av_visible_speaker_conditioning
                or self.config.use_video_av_visible_speech_gate
                or self.config.use_video_av_visible_speech_conditioning
            ):
                visible_roles = batch.get("visible_roles")
                if visible_roles is None:
                    raise ValueError(
                        "Video visible-speaker conditioning requires batch['visible_roles']"
                    )
                visible_speaker_positions = (
                    video_positions[:, :, :video_seq_len]
                    if use_causalcine_teacher_forcing
                    else video_positions
                )
                computed_visible_speaker_ids, computed_a2v_residual_gate = (
                    build_active_visible_speaker_conditioning(
                        batch_audio_segments=batch.get(
                            "audio_segments",
                            [[] for _ in range(batch_size)],
                        ),
                        batch_visible_roles=visible_roles,
                        batch_shot_ids=batch.get(
                            "shot_ids",
                            [[] for _ in range(batch_size)],
                        ),
                        batch_shot_cut_frames=batch.get(
                            "shot_cut_frames",
                            [[] for _ in range(batch_size)],
                        ),
                        video_positions=visible_speaker_positions,
                        num_latent_frames=num_frames,
                        height=height,
                        width=width,
                        max_speakers=self.config.max_audio_speakers,
                    )
                )
                if self.config.use_video_av_visible_speech_conditioning:
                    visible_speech_state = visible_speech_state_from_ids(
                        computed_visible_speaker_ids,
                        dtype=video_positions.dtype,
                    )
                else:
                    a2v_residual_gate = computed_a2v_residual_gate
                if self.config.use_video_av_visible_speaker_conditioning:
                    visible_speaker_ids = computed_visible_speaker_ids
                if use_causalcine_teacher_forcing:
                    if visible_speaker_ids is not None:
                        visible_speaker_ids = torch.cat(
                            [visible_speaker_ids, visible_speaker_ids],
                            dim=1,
                        )
                    if a2v_residual_gate is not None:
                        a2v_residual_gate = torch.cat(
                            [a2v_residual_gate, a2v_residual_gate],
                            dim=1,
                        )
                    if visible_speech_state is not None:
                        visible_speech_state = torch.cat(
                            [visible_speech_state, visible_speech_state],
                            dim=1,
                        )
            elif self.config.use_video_av_visible_role_set_conditioning:
                visible_roles = batch.get("visible_roles")
                if visible_roles is None:
                    raise ValueError(
                        "Video visible role-set conditioning requires batch['visible_roles']"
                    )
                visible_role_mask = build_visible_role_mask(
                    batch_visible_roles=visible_roles,
                    batch_shot_ids=batch.get(
                        "shot_ids",
                        [[] for _ in range(batch_size)],
                    ),
                    batch_shot_cut_frames=batch.get(
                        "shot_cut_frames",
                        [[] for _ in range(batch_size)],
                    ),
                    num_latent_frames=num_frames,
                    height=height,
                    width=width,
                    device=video_positions.device,
                    dtype=video_positions.dtype,
                    max_speakers=VISIBLE_ROLE_CHANNELS,
                )
                if use_causalcine_teacher_forcing:
                    visible_role_mask = torch.cat(
                        [visible_role_mask, visible_role_mask],
                        dim=1,
                    )

            # Create video Modality
            video_modality = Modality(
                enabled=True,
                sigma=sigmas,
                latent=noisy_video,
                timesteps=video_timesteps,
                positions=video_positions,
                context=video_prompt_embeds,
                context_mask=video_context_mask,
                attention_mask=video_self_attn_mask,
                visible_speaker_ids=visible_speaker_ids,
                visible_role_mask=visible_role_mask,
                a2v_residual_gate=a2v_residual_gate,
                visible_speech_state=visible_speech_state,
            )

        # Handle audio if enabled
        audio_modality = None
        audio_targets = None
        audio_loss_mask = None

        do_sparse_self = self.config.use_shot_sparse_attention or self._use_audio_sparse_self_attention()
        do_sparse_cross = self.config.use_shot_sparse_attention or self.config.use_sparse_cross_attention

        if self.config.with_audio:
            audio_text_global_range = batch.get("audio_text_global_range", batch.get("text_global_range"))
            audio_text_vision_global_range = batch.get(
                "audio_text_vision_global_range",
                batch.get("text_vision_global_range"),
            )
            audio_text_speech_global_range = batch.get(
                "audio_text_speech_global_range",
                batch.get("text_speech_global_range"),
            )
            audio_text_audio_ranges = batch.get("audio_text_audio_ranges", batch.get("text_audio_ranges"))
            audio_text_total_valid = batch.get("audio_text_total_valid", batch.get("text_total_valid"))
            audio_modality, audio_targets, audio_loss_mask = self._prepare_audio_inputs(
                batch=batch,
                sigmas=sigmas,
                audio_prompt_embeds=audio_prompt_embeds,
                prompt_attention_mask=audio_prompt_attention_mask,
                batch_size=batch_size,
                device=device,
                dtype=dtype,
                shot_cut_frames=batch.get("shot_cut_frames", [[]])[0]
                if do_sparse_self
                else None,
                audio_timestamps=batch.get("audio_timestamps", [[]])[0]
                if (do_sparse_self or do_sparse_cross or self.config.use_av_mask_cross_attention)
                else None,
                text_global_range=audio_text_global_range[0]
                if (do_sparse_cross and audio_text_global_range is not None)
                else None,
                text_vision_global_range=audio_text_vision_global_range
                if audio_text_vision_global_range is not None
                else None,
                text_speech_global_range=audio_text_speech_global_range
                if audio_text_speech_global_range is not None
                else None,
                text_shot_ranges=audio_text_audio_ranges[0]
                if (do_sparse_cross and audio_text_audio_ranges is not None)
                else None,
                text_total_valid=int(audio_text_total_valid[0])
                if (do_sparse_cross and audio_text_total_valid is not None)
                else None,
                do_sparse_self=do_sparse_self,
                do_sparse_cross=do_sparse_cross,
                do_av_mask_cross_attention=self.config.use_av_mask_cross_attention,
                shot_cut_frames_for_av=batch.get("shot_cut_frames", [[]])[0]
                if self.config.use_av_mask_cross_attention
                else None,
                v_bounds_for_av=v_bounds if (self.config.use_av_mask_cross_attention and not skip_video and v_bounds is not None) else None,
                video_seq_len_for_av=video_seq_len if self.config.use_av_mask_cross_attention else None,
                fps_for_av=fps if self.config.use_av_mask_cross_attention else None,
            )

        return ModelInputs(
            video=video_modality,
            audio=audio_modality,
            video_targets=video_targets,
            audio_targets=audio_targets,
            video_loss_mask=video_loss_mask,
            audio_loss_mask=audio_loss_mask,
        )

    def _prepare_audio_inputs(
        self,
        batch: dict[str, Any],
        sigmas: Tensor,
        audio_prompt_embeds: Tensor,
        prompt_attention_mask: Tensor,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        # Optional: sparse-attention parameters (only non-None when use_shot_sparse_attention=True)
        shot_cut_frames: list[int] | None = None,
        audio_timestamps: list[float] | None = None,
        text_global_range: Tensor | None = None,
        text_vision_global_range: Tensor | None = None,
        text_speech_global_range: Tensor | None = None,
        text_shot_ranges: Tensor | None = None,
        text_total_valid: int | None = None,
        do_sparse_self: bool = False,
        do_sparse_cross: bool = False,
        # Optional: AV cross-attention mask parameters
        do_av_mask_cross_attention: bool = False,
        shot_cut_frames_for_av: list[int] | None = None,
        v_bounds_for_av: list[tuple[int, int]] | None = None,
        video_seq_len_for_av: int | None = None,
        fps_for_av: float | None = None,
    ) -> tuple[Modality, Tensor, Tensor]:
        """Prepare audio inputs for joint audio-video training.

        Args:
            batch: Raw batch data containing audio_latents
            sigmas: Sampled sigma values (same as video)
            audio_prompt_embeds: Audio context embeddings
            prompt_attention_mask: Attention mask for context
            batch_size: Batch size
            device: Target device
            dtype: Target dtype
            shot_cut_frames: Video shot-cut frame indices (for video-aligned audio masking)
            audio_timestamps: Audio segment boundaries in seconds
            text_global_range: (2,) tensor with global token range
            text_shot_ranges:  (N, 2) tensor with per-shot text token ranges

        Returns:
            Tuple of (audio_modality, audio_targets, audio_loss_mask)
        """
        # Get audio latents - dataset provides uniform non-patchified format [B, C, T, F]
        audio_data = batch["audio_latents"]
        audio_latents = audio_data["latents"]

        # Patchify audio latents: [B, C, T, F] -> [B, T, C*F]
        audio_latents = self._audio_patchifier.patchify(audio_latents)

        audio_seq_len = audio_latents.shape[1]

        # Sample audio noise
        audio_noise = torch.randn_like(audio_latents)

        # Apply noise to audio (same sigma as video)
        sigmas_expanded = sigmas.view(-1, 1, 1)
        noisy_audio = (1 - sigmas_expanded) * audio_latents + sigmas_expanded * audio_noise

        # Compute audio targets
        audio_targets = audio_noise - audio_latents

        # Audio timesteps: all tokens use the sampled sigma (no conditioning mask)
        audio_timesteps = sigmas.view(-1, 1).expand(-1, audio_seq_len)

        # Generate audio positions
        audio_positions = self._get_audio_positions(
            num_time_steps=audio_seq_len,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )

        ref_audio_embeds: Tensor | None = None
        ref_audio_tokens: Tensor | None = None
        ref_audio_token_mask: Tensor | None = None
        ref_audio_available: Tensor | None = None
        ref_audio_prepend_tokens: Tensor | None = None
        ref_audio_prepend_mask: Tensor | None = None
        ref_audio_concat_tokens: Tensor | None = None
        ref_audio_concat_mask: Tensor | None = None
        ref_audio_prepend_speaker_ids: Tensor | None = None
        ref_audio_loss_mask: Tensor | None = None
        drop_global_audio_text = torch.zeros(batch_size, device=device, dtype=torch.bool)
        if self.config.use_audio_ref_conditioning:
            ref_audio = batch.get("ref_audio")
            if ref_audio is not None:
                ref_audio_embeds = ref_audio["embeds"].to(device=device, dtype=dtype)
                ref_audio_tokens = ref_audio.get("tokens")
                if ref_audio_tokens is not None:
                    ref_audio_tokens = ref_audio_tokens.to(device=device, dtype=dtype)
                ref_audio_token_mask = ref_audio.get("token_mask")
                if ref_audio_token_mask is not None:
                    ref_audio_token_mask = ref_audio_token_mask.to(device=device)
                ref_audio_available = ref_audio["available"].to(device=device)
            else:
                ref_audio_embeds = torch.zeros(
                    batch_size,
                    self.config.max_audio_speakers + 1,
                    audio_latents.shape[-1],
                    device=device,
                    dtype=dtype,
                )
                ref_audio_available = torch.zeros(
                    batch_size,
                    self.config.max_audio_speakers + 1,
                    device=device,
                    dtype=torch.bool,
                )
                ref_audio_tokens = torch.zeros(
                    batch_size,
                    self.config.max_audio_speakers + 1,
                    self.config.max_ref_audio_tokens,
                    audio_latents.shape[-1],
                    device=device,
                    dtype=dtype,
                )
                ref_audio_token_mask = torch.zeros(
                    batch_size,
                    self.config.max_audio_speakers + 1,
                    self.config.max_ref_audio_tokens,
                    device=device,
                    dtype=torch.bool,
                )

            if ref_audio_available is not None:
                ref_audio_available, ref_audio_token_mask, drop_global_audio_text = self._apply_ref_condition_dropout(
                    ref_audio_available=ref_audio_available,
                    ref_audio_token_mask=ref_audio_token_mask,
                    device=device,
                )

        speaker_ids: Tensor | None = None
        needs_speaker_ids = (
            self.config.use_audio_speaker_conditioning
            or self.config.use_audio_av_speaker_conditioning
            or self.config.use_audio_ref_conditioning
            or (
                self.config.use_audio_ref_mel_conditioning
                and (
                    self.config.audio_ref_mel_routing != "none"
                    or (
                        self.config.use_audio_ref_mel_loss_mask
                        and self.config.audio_ref_mel_loss_mask_mode in {"speech", "character1"}
                    )
                )
            )
        )
        if needs_speaker_ids:
            speaker_ids = build_batched_active_speaker_ids(
                batch.get("audio_segments", [[] for _ in range(batch_size)]),
                audio_seq_len=audio_seq_len,
                device=device,
                max_speakers=self.config.max_audio_speakers,
            )

        if self.config.use_audio_ref_mel_conditioning:
            ref_mels = batch.get("audio_ref_mels")
            if ref_mels is None:
                raise ValueError("use_audio_ref_mel_conditioning=True requires batch['audio_ref_mels']")

            ref_audio_prepend_tokens = ref_mels["tokens"].to(device=device, dtype=dtype)
            ref_audio_prepend_mask = ref_mels.get("token_mask")
            if ref_audio_prepend_mask is not None:
                ref_audio_prepend_mask = ref_audio_prepend_mask.to(device=device).bool()
            ref_audio_loss_mask = ref_mels.get("loss_mask")
            if ref_audio_loss_mask is not None:
                ref_audio_loss_mask = ref_audio_loss_mask.to(device=device).bool()
            ref_audio_prepend_speaker_ids = ref_mels.get("speaker_ids")
            if ref_audio_prepend_speaker_ids is not None:
                ref_audio_prepend_speaker_ids = ref_audio_prepend_speaker_ids.to(device=device).long()

            if ref_audio_prepend_tokens.shape[1] != audio_seq_len:
                ref_audio_prepend_tokens = F.interpolate(
                    ref_audio_prepend_tokens.transpose(1, 2),
                    size=audio_seq_len,
                    mode="linear",
                    align_corners=False,
                ).transpose(1, 2)
                if ref_audio_prepend_mask is not None:
                    ref_audio_prepend_mask = (
                        F.interpolate(
                            ref_audio_prepend_mask[:, None].float(),
                            size=audio_seq_len,
                            mode="nearest",
                        )
                        .squeeze(1)
                        .bool()
                    )
                if ref_audio_loss_mask is not None:
                    ref_audio_loss_mask = (
                        F.interpolate(
                            ref_audio_loss_mask[:, None].float(),
                            size=audio_seq_len,
                            mode="nearest",
                        )
                        .squeeze(1)
                        .bool()
                    )
                if ref_audio_prepend_speaker_ids is not None:
                    ref_audio_prepend_speaker_ids = (
                        F.interpolate(
                            ref_audio_prepend_speaker_ids[:, None].float(),
                            size=audio_seq_len,
                            mode="nearest",
                        )
                        .squeeze(1)
                        .long()
                    )

            if self.config.audio_ref_mel_conditioning_mode in {"concat_hidden", "concat_hidden_dense"}:
                routed_concat_ref = self.config.audio_ref_mel_routing != "none"
                if routed_concat_ref and (speaker_ids is None or ref_audio_prepend_speaker_ids is None):
                    raise ValueError(
                        f"audio_ref_mel_conditioning_mode='concat_hidden' with "
                        f"audio_ref_mel_routing={self.config.audio_ref_mel_routing!r} requires "
                        "target speaker ids and ref_mels['speaker_ids']"
                    )
                if ref_audio_prepend_mask is None:
                    ref_audio_prepend_mask = torch.ones(
                        batch_size,
                        ref_audio_prepend_tokens.shape[1],
                        dtype=torch.bool,
                        device=device,
                    )
                visible_ref = ref_audio_prepend_mask
                ref_speakers = ref_audio_prepend_speaker_ids
                if self.config.audio_ref_mel_routing == "character1":
                    ref_allowed = ref_speakers == 1
                    ref_audio_concat_mask = self._apply_audio_ref_mel_random_mask(ref_allowed & visible_ref)
                    ref_audio_concat_mask = self._drop_short_audio_ref_mel(ref_audio_concat_mask)
                    ref_audio_concat_mask = self._cap_audio_ref_mel_visible_tokens(ref_audio_concat_mask)
                elif self.config.audio_ref_mel_routing == "same_speaker":
                    ref_audio_concat_mask = self._apply_audio_ref_mel_random_mask((ref_speakers > 0) & visible_ref)
                    ref_audio_concat_mask = self._drop_short_audio_ref_mel(ref_audio_concat_mask)
                    ref_audio_concat_mask = self._cap_audio_ref_mel_visible_tokens(ref_audio_concat_mask)
                elif self.config.audio_ref_mel_routing == "none":
                    ref_audio_concat_mask = self._apply_audio_ref_mel_random_mask(visible_ref)
                    ref_audio_concat_mask = self._drop_short_audio_ref_mel(ref_audio_concat_mask)
                    ref_audio_concat_mask = self._cap_audio_ref_mel_visible_tokens(ref_audio_concat_mask)
                else:
                    raise ValueError(f"Unknown audio_ref_mel_routing={self.config.audio_ref_mel_routing!r}")
                if self.config.audio_ref_mel_conditioning_mode == "concat_hidden_dense":
                    if self.config.audio_ref_mel_routing != "character1":
                        raise ValueError("concat_hidden_dense currently supports character1 routing only")
                    ref_audio_concat_tokens, ref_audio_concat_mask = self._compact_ref_mel_tokens(
                        ref_audio_prepend_tokens,
                        ref_audio_concat_mask,
                    )
                else:
                    ref_audio_concat_tokens = ref_audio_prepend_tokens * ref_audio_concat_mask[:, :, None].to(dtype)
                ref_audio_prepend_tokens = None
                ref_audio_prepend_mask = None
            elif self.config.audio_ref_mel_routing != "none":
                if speaker_ids is None or ref_audio_prepend_speaker_ids is None:
                    raise ValueError(
                        f"audio_ref_mel_routing={self.config.audio_ref_mel_routing!r} requires "
                        "target speaker ids and ref_mels['speaker_ids']"
                    )
                if ref_audio_prepend_mask is None:
                    ref_audio_prepend_mask = torch.ones(
                        batch_size,
                        ref_audio_prepend_tokens.shape[1],
                        dtype=torch.bool,
                        device=device,
                    )
                visible_ref = ref_audio_prepend_mask
                ref_speakers = ref_audio_prepend_speaker_ids
                if self.config.audio_ref_mel_routing == "character1":
                    query_allowed = speaker_ids == 1
                    ref_allowed = ref_speakers == 1
                    visible_ref = self._apply_audio_ref_mel_random_mask(ref_allowed & visible_ref)
                    visible_ref = self._drop_short_audio_ref_mel(visible_ref)
                    visible_ref = self._cap_audio_ref_mel_visible_tokens(visible_ref)
                    ref_audio_prepend_mask = (
                        query_allowed[:, :, None]
                        & visible_ref[:, None, :]
                    )
                elif self.config.audio_ref_mel_routing == "same_speaker":
                    visible_ref = self._apply_audio_ref_mel_random_mask((ref_speakers > 0) & visible_ref)
                    visible_ref = self._drop_short_audio_ref_mel(visible_ref)
                    visible_ref = self._cap_audio_ref_mel_visible_tokens(visible_ref)
                    ref_audio_prepend_mask = (
                        (speaker_ids[:, :, None] > 0)
                        & (speaker_ids[:, :, None] == ref_speakers[:, None, :])
                        & visible_ref[:, None, :]
                    )
                else:
                    raise ValueError(f"Unknown audio_ref_mel_routing={self.config.audio_ref_mel_routing!r}")
            elif self.config.audio_ref_mel_conditioning_mode != "prepend":
                raise ValueError(
                    f"Unknown audio_ref_mel_conditioning_mode={self.config.audio_ref_mel_conditioning_mode!r}"
                )

        audio_prompt_attention_mask = prompt_attention_mask
        if bool(drop_global_audio_text.any()):
            audio_prompt_attention_mask = self._drop_global_audio_caption_tokens(
                prompt_attention_mask=prompt_attention_mask,
                drop_samples=drop_global_audio_text,
                vision_global_range=text_vision_global_range,
                speech_global_range=text_speech_global_range,
            )

        # ── Audio sparse attention masks ──────────────────────────────────────
        # Mirrors video sparse attention structure exactly.
        audio_self_attn_mask: Tensor | None = None
        audio_context_mask: Tensor | None = audio_prompt_attention_mask

        if audio_timestamps is not None:
            if isinstance(audio_timestamps, Tensor):
                audio_timestamps = audio_timestamps.tolist()

            a_bounds = audio_shot_boundaries(audio_timestamps, audio_seq_len)

            if len(a_bounds) > 1 and do_sparse_self:
                a_sa_mask_2d = build_shot_self_attn_mask(
                    a_bounds, audio_seq_len, device=device, dtype=dtype
                )
                audio_self_attn_mask = a_sa_mask_2d.unsqueeze(0).expand(batch_size, -1, -1)
                audio_self_attn_mask = self._apply_audio_self_attn_mask_schedule(
                    audio_self_attn_mask=audio_self_attn_mask,
                    sigmas=sigmas,
                )

            if do_sparse_cross and text_global_range is not None and text_shot_ranges is not None:
                T_text = audio_prompt_embeds.shape[1]
                g_range = text_global_range.tolist()
                s_ranges_raw = text_shot_ranges.tolist()
                text_audio_ranges_list = [
                    (int(s), int(e))
                    for s, e in s_ranges_raw
                    if s >= 0 and e >= 0
                ]
                # print(f"[audio_mask_debug] a_bounds={a_bounds}")
                # print(f"[audio_mask_debug] global_range={g_range}")
                # print(f"[audio_mask_debug] text_audio_ranges={text_audio_ranges_list}")
                # print(f"[audio_mask_debug] text_total_valid={text_total_valid}")
                if self.config.enable_shifted_pair_head_mask:
                    audio_context_mask = build_shifted_pair_cross_attn_mask(
                        shot_boundaries=a_bounds,
                        text_global_start=int(g_range[0]),
                        text_global_end=int(g_range[1]),
                        text_shot_ranges=text_audio_ranges_list,
                        T_query=audio_seq_len,
                        T_text=T_text,
                        batch_size=batch_size,
                        num_heads=self.config.shifted_pair_num_heads,
                        shifted_pair_head_ratio=self.config.shifted_pair_head_ratio,
                        device=device,
                        dtype=dtype,
                        text_total_valid=text_total_valid,
                        keep_current_only_heads=self.config.keep_current_only_heads,
                        full_attention_heads=self.config.full_attention_heads,
                        full_attention_paired_mask=self.config.full_attention_paired_mask,
                        mask_value=self.config.cross_attn_mask_value,
                    )
                else:
                    audio_context_mask = build_cross_attn_mask_from_batch(
                        shot_boundaries=a_bounds,
                        text_global_start=int(g_range[0]),
                        text_global_end=int(g_range[1]),
                        text_shot_ranges=text_audio_ranges_list,
                        T_query=audio_seq_len,
                        T_text=T_text,
                        batch_size=batch_size,
                        device=device,
                        dtype=dtype,
                        text_total_valid=text_total_valid,
                        mask_value=self.config.cross_attn_mask_value,
                    )
                audio_context_mask = self._apply_cross_attn_mask_schedule(
                    audio_context_mask=audio_context_mask,
                    prompt_attention_mask=audio_prompt_attention_mask,
                    sigmas=sigmas,
                )

        # ── Audio-Video cross-attention temporal overlap mask ─────────────────
        av_cross_mask: Tensor | None = None

        if (
            do_av_mask_cross_attention
            and audio_timestamps is not None
            and shot_cut_frames_for_av is not None
            and v_bounds_for_av is not None
            and video_seq_len_for_av is not None
            and fps_for_av is not None
        ):
            if isinstance(shot_cut_frames_for_av, Tensor):
                shot_cut_frames_for_av = shot_cut_frames_for_av.tolist()
            # a_bounds is already computed above inside `if audio_timestamps is not None`
            av_cross_mask = build_av_cross_attn_mask(
                video_boundaries=v_bounds_for_av,
                audio_boundaries=a_bounds,
                shot_cut_frames=shot_cut_frames_for_av,
                audio_timestamps=audio_timestamps,
                fps=fps_for_av,
                video_seq_len=video_seq_len_for_av,
                audio_seq_len=audio_seq_len,
                batch_size=batch_size,
                device=device,
                dtype=dtype,
            )
            av_cross_mask = self._apply_av_cross_attn_mask_schedule(
                av_cross_mask=av_cross_mask,
                sigmas=sigmas,
            )

        if self.config.use_audio_ref_mel_conditioning and not getattr(self, "_logged_audio_ref_mel_mode", False):
            logger.info(
                "audio_ref_mel mode=%s prepend_shape=%s concat_shape=%s",
                self.config.audio_ref_mel_conditioning_mode,
                None if ref_audio_prepend_tokens is None else tuple(ref_audio_prepend_tokens.shape),
                None if ref_audio_concat_tokens is None else tuple(ref_audio_concat_tokens.shape),
            )
            self._logged_audio_ref_mel_mode = True

        # Create audio Modality
        audio_modality = Modality(
            enabled=True,
            latent=noisy_audio,
            sigma=sigmas,
            timesteps=audio_timesteps,
            positions=audio_positions,
            context=audio_prompt_embeds,
            context_mask=audio_context_mask,
            attention_mask=audio_self_attn_mask,
            av_cross_mask=av_cross_mask,
            speaker_ids=speaker_ids,
            ref_audio_embeds=ref_audio_embeds,
            ref_audio_tokens=ref_audio_tokens,
            ref_audio_token_mask=ref_audio_token_mask,
            ref_audio_available=ref_audio_available,
            ref_audio_prepend_tokens=ref_audio_prepend_tokens,
            ref_audio_prepend_mask=ref_audio_prepend_mask,
            ref_audio_concat_tokens=ref_audio_concat_tokens,
            ref_audio_concat_mask=ref_audio_concat_mask,
        )

        # Audio loss mask: all tokens contribute to loss (no conditioning)
        audio_loss_mask = torch.ones(batch_size, audio_seq_len, dtype=torch.bool, device=device)
        if self.config.use_audio_ref_mel_conditioning and self.config.use_audio_ref_mel_loss_mask:
            if self.config.audio_ref_mel_loss_mask_mode == "hidden":
                if ref_audio_loss_mask is not None:
                    audio_loss_mask = audio_loss_mask & ref_audio_loss_mask
            elif self.config.audio_ref_mel_loss_mask_mode == "speech":
                if speaker_ids is None:
                    raise ValueError("audio_ref_mel_loss_mask_mode='speech' requires target speaker ids")
                audio_loss_mask = audio_loss_mask & (speaker_ids > 0)
            elif self.config.audio_ref_mel_loss_mask_mode == "character1":
                if speaker_ids is None:
                    raise ValueError("audio_ref_mel_loss_mask_mode='character1' requires target speaker ids")
                audio_loss_mask = audio_loss_mask & (speaker_ids == 1)
            elif self.config.audio_ref_mel_loss_mask_mode == "all":
                pass
            else:
                raise ValueError(
                    f"Unknown audio_ref_mel_loss_mask_mode={self.config.audio_ref_mel_loss_mask_mode!r}"
                )

        return audio_modality, audio_targets, audio_loss_mask

    def _apply_ref_condition_dropout(
        self,
        ref_audio_available: Tensor,
        ref_audio_token_mask: Tensor | None,
        device: torch.device,
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        """Sample full/ref-forced/text-fallback condition states for has-ref samples."""
        has_ref = ref_audio_available[:, 1:].any(dim=1)
        drop_ref = torch.zeros_like(has_ref)
        drop_global_audio_text = torch.zeros_like(has_ref)

        full_p = self.config.ref_condition_full_p
        ref_forced_p = self.config.ref_condition_ref_forced_p
        text_fallback_p = self.config.ref_condition_text_fallback_p
        schedule_total = full_p + ref_forced_p + text_fallback_p

        if schedule_total > 0:
            probs = torch.rand(ref_audio_available.shape[0], device=device) * schedule_total
            ref_forced_cutoff = full_p + ref_forced_p
            drop_global_audio_text = has_ref & (probs >= full_p) & (probs < ref_forced_cutoff)
            drop_ref = has_ref & (probs >= ref_forced_cutoff)
        elif self.config.ref_audio_dropout > 0:
            drop_ref = has_ref & (torch.rand(ref_audio_available.shape[0], device=device) < self.config.ref_audio_dropout)

        if bool(drop_ref.any()):
            keep = (~drop_ref)[:, None]
            ref_audio_available = ref_audio_available & keep
            if ref_audio_token_mask is not None:
                ref_audio_token_mask = ref_audio_token_mask & ref_audio_available[..., None]

        return ref_audio_available, ref_audio_token_mask, drop_global_audio_text

    @staticmethod
    def _drop_global_audio_caption_tokens(
        prompt_attention_mask: Tensor,
        drop_samples: Tensor,
        vision_global_range: Tensor | None,
        speech_global_range: Tensor | None,
    ) -> Tensor:
        mask = prompt_attention_mask.clone()
        for token_range in (vision_global_range, speech_global_range):
            if token_range is None:
                continue
            if token_range.ndim == 1:
                ranges = token_range[None, :].expand(mask.shape[0], -1)
            else:
                ranges = token_range
            for batch_idx in torch.nonzero(drop_samples, as_tuple=False).flatten().tolist():
                start = int(ranges[batch_idx, 0].item())
                end = int(ranges[batch_idx, 1].item())
                if end > start:
                    mask[batch_idx, start:end] = 0
        return mask

    def _apply_cross_attn_mask_schedule(
        self,
        audio_context_mask: Tensor,
        prompt_attention_mask: Tensor,
        sigmas: Tensor,
    ) -> Tensor:
        """Switch low-sigma training samples from masked text attention to full text attention."""
        if self.config.cross_attn_mask_schedule != "early-mask-late-full":
            return audio_context_mask

        threshold = 1.0 - self.config.cross_attn_mask_switch_ratio
        use_mask = (sigmas >= threshold).view(-1, 1, 1, 1)
        if bool(use_mask.all()):
            return audio_context_mask

        full_context_mask = self._expand_prompt_mask_like(prompt_attention_mask, audio_context_mask)
        return torch.where(use_mask, audio_context_mask, full_context_mask)

    def _apply_audio_self_attn_mask_schedule(
        self,
        audio_self_attn_mask: Tensor,
        sigmas: Tensor,
    ) -> Tensor:
        """Switch low-sigma training samples from segment-sparse audio self-attention to full attention."""
        if self.config.audio_self_attn_mask_schedule != "early-sparse-late-full":
            return audio_self_attn_mask

        threshold = 1.0 - self.config.audio_self_attn_mask_switch_ratio
        use_mask = (sigmas >= threshold).view(-1, 1, 1)
        if bool(use_mask.all()):
            return audio_self_attn_mask

        full_self_mask = torch.ones_like(audio_self_attn_mask)
        return torch.where(use_mask, audio_self_attn_mask, full_self_mask)

    def _apply_audio_ref_mel_random_mask(self, visible_ref: Tensor) -> Tensor:
        min_ratio = float(self.config.audio_ref_mel_mask_min_ratio)
        max_ratio = float(self.config.audio_ref_mel_mask_max_ratio)
        if max_ratio <= 0.0:
            return visible_ref

        min_ratio = max(0.0, min(min_ratio, 1.0))
        max_ratio = max(min_ratio, min(max_ratio, 1.0))
        min_visible_tokens = int(self.config.audio_ref_mel_min_visible_tokens)
        masked_ref = visible_ref.clone()
        for batch_idx in range(masked_ref.shape[0]):
            visible_idx = masked_ref[batch_idx].nonzero(as_tuple=False).flatten()
            num_visible = int(visible_idx.numel())
            if num_visible <= 1:
                continue
            ratio = torch.empty((), device=masked_ref.device).uniform_(min_ratio, max_ratio).item()
            mask_len = int(round(num_visible * ratio))
            max_mask_len = num_visible - 1
            if min_visible_tokens > 0:
                max_mask_len = min(max_mask_len, max(0, num_visible - min_visible_tokens))
            mask_len = max(0, min(mask_len, max_mask_len))
            if mask_len == 0:
                continue
            start = int(torch.randint(0, num_visible - mask_len + 1, (1,), device=masked_ref.device).item())
            masked_ref[batch_idx, visible_idx[start : start + mask_len]] = False
        return masked_ref

    def _drop_short_audio_ref_mel(self, visible_ref: Tensor) -> Tensor:
        min_visible_tokens = int(self.config.audio_ref_mel_min_visible_tokens)
        if min_visible_tokens <= 0:
            return visible_ref
        keep_ref = visible_ref.flatten(1).sum(dim=1) >= min_visible_tokens
        return visible_ref & keep_ref.view(-1, *([1] * (visible_ref.ndim - 1)))

    def _cap_audio_ref_mel_visible_tokens(self, visible_ref: Tensor) -> Tensor:
        max_visible_tokens = int(self.config.audio_ref_mel_max_visible_tokens)
        if max_visible_tokens <= 0:
            return visible_ref

        capped_ref = torch.zeros_like(visible_ref)
        for batch_idx in range(visible_ref.shape[0]):
            visible_idx = visible_ref[batch_idx].nonzero(as_tuple=False).flatten()
            num_visible = int(visible_idx.numel())
            if num_visible <= max_visible_tokens:
                capped_ref[batch_idx, visible_idx] = True
                continue
            start = int(
                torch.randint(
                    0,
                    num_visible - max_visible_tokens + 1,
                    (1,),
                    device=visible_ref.device,
                ).item()
            )
            capped_ref[batch_idx, visible_idx[start : start + max_visible_tokens]] = True
        return capped_ref

    @staticmethod
    def _compact_ref_mel_tokens(tokens: Tensor, visible_ref: Tensor) -> tuple[Tensor, Tensor]:
        """Pack visible routed ref tokens into a dense per-sample sequence."""
        visible_ref = visible_ref.bool()
        counts = visible_ref.sum(dim=1)
        max_count = max(1, int(counts.max().item()))
        dense_tokens = tokens.new_zeros(tokens.shape[0], max_count, tokens.shape[-1])
        dense_mask = torch.zeros(tokens.shape[0], max_count, dtype=torch.bool, device=tokens.device)
        for batch_idx in range(tokens.shape[0]):
            selected = tokens[batch_idx, visible_ref[batch_idx]]
            count = selected.shape[0]
            if count == 0:
                continue
            dense_tokens[batch_idx, :count] = selected
            dense_mask[batch_idx, :count] = True
        return dense_tokens, dense_mask

    def _apply_av_cross_attn_mask_schedule(
        self,
        av_cross_mask: Tensor,
        sigmas: Tensor,
    ) -> Tensor:
        """Switch low-sigma training samples from masked AV cross-attention to full AV attention."""
        if self.config.av_cross_attn_mask_schedule != "early-mask-late-full":
            return av_cross_mask

        threshold = 1.0 - self.config.av_cross_attn_mask_switch_ratio
        use_mask = (sigmas >= threshold).view(-1, 1, 1, 1)
        if bool(use_mask.all()):
            return av_cross_mask

        full_av_mask = torch.zeros_like(av_cross_mask)
        return torch.where(use_mask, av_cross_mask, full_av_mask)

    @staticmethod
    def _expand_prompt_mask_like(prompt_attention_mask: Tensor, target_mask: Tensor) -> Tensor:
        """Broadcast the regular prompt mask to the 4-D cross-attention mask shape."""
        full_context_mask = prompt_attention_mask.to(device=target_mask.device, dtype=target_mask.dtype)
        if full_context_mask.ndim == 2:
            full_context_mask = full_context_mask[:, None, None, :]
        elif full_context_mask.ndim == 3:
            full_context_mask = full_context_mask[:, None, :, :]
        return full_context_mask.expand_as(target_mask)

    def _use_video_sparse_self_attention(self) -> bool:
        if self.config.use_video_sparse_self_attention is not None:
            return self.config.use_video_sparse_self_attention
        return self.config.use_sparse_self_attention

    def _use_audio_sparse_self_attention(self) -> bool:
        if self.config.use_audio_sparse_self_attention is not None:
            return self.config.use_audio_sparse_self_attention
        return self.config.use_sparse_self_attention

    def compute_loss(
        self,
        video_pred: Tensor | None,
        audio_pred: Tensor | None,
        inputs: ModelInputs,
    ) -> Tensor:
        """Compute masked MSE loss for video and optionally audio."""
        # Video loss
        if video_pred is not None and inputs.video_targets is not None:
            video_loss = (video_pred - inputs.video_targets).pow(2)
            video_loss_mask = inputs.video_loss_mask.unsqueeze(-1).float()
            video_loss = video_loss.mul(video_loss_mask).div(video_loss_mask.mean())
            video_loss = video_loss.mean()
        else:
            video_loss = torch.tensor(0.0, device=audio_pred.device if audio_pred is not None else "cpu")

        # If no audio, return video loss only
        if not self.config.with_audio or audio_pred is None or inputs.audio_targets is None:
            return video_loss

        audio_loss = (audio_pred - inputs.audio_targets).pow(2)
        if inputs.audio_loss_mask is not None:
            audio_loss_mask = inputs.audio_loss_mask.unsqueeze(-1).to(device=audio_loss.device, dtype=audio_loss.dtype)
            denom = (audio_loss_mask.sum() * audio_loss.shape[-1]).clamp_min(1.0)
            audio_loss = audio_loss.mul(audio_loss_mask).sum() / denom
        else:
            audio_loss = audio_loss.mean()

        # Combined loss with weights
        total_loss = self.config.video_loss_weight * video_loss + self.config.audio_loss_weight * audio_loss
        contrastive_loss = self._compute_audio_ref_mel_contrastive_loss(audio_pred, inputs)
        if contrastive_loss is not None:
            total_loss = total_loss + self.config.audio_ref_mel_contrastive_loss_weight * contrastive_loss
        print(f'video_loss: {video_loss.item():.6f} (w={self.config.video_loss_weight}), '
              f'audio_loss: {audio_loss.item():.6f} (w={self.config.audio_loss_weight}), '
              f'audio_ref_contrastive_loss: '
              f'{0.0 if contrastive_loss is None else contrastive_loss.item():.6f} '
              f'(w={self.config.audio_ref_mel_contrastive_loss_weight}), '
              f'total_loss: {total_loss.item():.6f}')
        return total_loss

    def _compute_audio_ref_mel_contrastive_loss(
        self,
        audio_pred: Tensor,
        inputs: ModelInputs,
    ) -> Tensor | None:
        weight = float(self.config.audio_ref_mel_contrastive_loss_weight)
        if weight <= 0.0 or inputs.audio is None:
            return None

        ref_tokens = inputs.audio.ref_audio_concat_tokens
        ref_mask = inputs.audio.ref_audio_concat_mask
        if ref_tokens is None or ref_mask is None or inputs.audio_loss_mask is None:
            self._log_audio_ref_mel_contrastive_debug(
                "missing_inputs",
                has_ref_tokens=ref_tokens is not None,
                has_ref_mask=ref_mask is not None,
                has_audio_loss_mask=inputs.audio_loss_mask is not None,
            )
            return None

        target_mask = inputs.audio_loss_mask.to(device=audio_pred.device).bool()
        ref_mask = ref_mask.to(device=audio_pred.device).bool()
        min_ref_tokens = max(1, int(self.config.audio_ref_mel_min_visible_tokens))
        target_counts = target_mask.flatten(1).sum(dim=1)
        ref_counts = ref_mask.flatten(1).sum(dim=1)
        valid = (target_counts > 0) & (ref_counts >= min_ref_tokens)
        if int(valid.sum().item()) < 2:
            self._log_audio_ref_mel_contrastive_debug(
                "too_few_valid",
                target_counts=target_counts.detach().cpu().tolist(),
                ref_counts=ref_counts.detach().cpu().tolist(),
                valid_count=int(valid.sum().item()),
                min_ref_tokens=min_ref_tokens,
            )
            return None

        target_tokens = inputs.audio_hidden_states
        if (
            target_tokens is not None
            and target_tokens.shape[:2] == ref_tokens.shape[:2]
            and target_tokens.shape[-1] == ref_tokens.shape[-1]
        ):
            target_features = target_tokens.to(device=audio_pred.device, dtype=ref_tokens.dtype)
        elif ref_tokens.shape == audio_pred.shape:
            sigma = inputs.audio.sigma.to(device=audio_pred.device, dtype=audio_pred.dtype)
            if sigma.ndim == 1:
                sigma = sigma.view(-1, 1, 1)
            elif sigma.ndim == 2:
                sigma = sigma.unsqueeze(-1)
            target_features = inputs.audio.latent.to(device=audio_pred.device, dtype=audio_pred.dtype) - sigma * audio_pred
        else:
            self._log_audio_ref_mel_contrastive_debug(
                "shape_mismatch",
                ref_shape=tuple(ref_tokens.shape),
                pred_shape=tuple(audio_pred.shape),
                hidden_shape=None if target_tokens is None else tuple(target_tokens.shape),
            )
            return None

        target_features = target_features[valid]
        ref_tokens = ref_tokens.to(device=audio_pred.device, dtype=target_features.dtype)[valid]
        target_mask = target_mask[valid]
        ref_mask = ref_mask[valid]

        target_pool = self._masked_mean_tokens(target_features, target_mask)
        ref_pool = self._masked_mean_tokens(ref_tokens, ref_mask)
        target_pool = F.normalize(target_pool.float(), dim=-1)
        ref_pool = F.normalize(ref_pool.float(), dim=-1)

        logits = target_pool @ ref_pool.transpose(0, 1)
        logits = logits / float(self.config.audio_ref_mel_contrastive_temperature)
        labels = torch.arange(logits.shape[0], device=logits.device)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.transpose(0, 1), labels))
        with torch.no_grad():
            offdiag = logits[~torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)]
            self._log_audio_ref_mel_contrastive_debug(
                "active",
                valid_count=int(valid.sum().item()),
                target_counts=target_counts.detach().cpu().tolist(),
                ref_counts=ref_counts.detach().cpu().tolist(),
                loss=float(loss.detach().float().cpu().item()),
                diag_mean=float(logits.diag().mean().detach().float().cpu().item()),
                offdiag_mean=float(offdiag.mean().detach().float().cpu().item()) if offdiag.numel() else 0.0,
            )
        return loss

    @staticmethod
    def _masked_mean_tokens(tokens: Tensor, mask: Tensor) -> Tensor:
        weights = mask.to(device=tokens.device, dtype=tokens.dtype).unsqueeze(-1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        return (tokens * weights).sum(dim=1) / denom

    def _log_audio_ref_mel_contrastive_debug(self, reason: str, **stats: Any) -> None:
        if getattr(self, "_logged_audio_ref_mel_contrastive_debug", False):
            return
        logger.info("audio_ref_contrastive_debug reason=%s stats=%s", reason, stats)
        self._logged_audio_ref_mel_contrastive_debug = True
