# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
"""Audio reference-only in-context training strategy.

This follows the ID-LoRA-style audio path:
- clean reference audio VAE latents are concatenated before noisy target audio latents
- reference audio uses timestep 0 and optional negative temporal positions
- audio loss is computed only on target audio tokens
- reference audio tokens can be blocked from target text cross-attention
"""

from typing import Any, Literal

import torch
from pydantic import Field
from torch import Tensor

from ltx_core.model.transformer.modality import Modality
from ltx_trainer import logger
from ltx_trainer.audio_speaker_conditioning import build_batched_active_speaker_ids
from ltx_trainer.timestep_samplers import TimestepSampler
from ltx_trainer.training_strategies.base_strategy import (
    DEFAULT_FPS,
    ModelInputs,
    TrainingStrategy,
    TrainingStrategyConfigBase,
)


class AudioRefOnlyICConfig(TrainingStrategyConfigBase):
    """Configuration for audio reference-only in-context LoRA training."""

    name: Literal["audio_ref_only_ic"] = "audio_ref_only_ic"

    first_frame_conditioning_p: float = Field(
        default=0.5,
        description="Probability of conditioning on the first frame during video training.",
        ge=0.0,
        le=1.0,
    )

    audio_latents_dir: str = Field(
        default="audio_latents",
        description="Directory name for target audio latents.",
    )

    reference_audio_latents_dir: str = Field(
        default="audio_ref_latents_c1_min86_mask03",
        description="Directory name for clean reference audio VAE latents.",
    )

    additional_reference_audio_latents_dirs: list[str] = Field(
        default_factory=list,
        description=(
            "Optional additional clean reference directories for character2, character3, ... . "
            "All configured reference sources are required for a training sample."
        ),
    )

    use_audio_text_local_only_embeddings: bool = Field(
        default=True,
        description="Use a separate precomputed text embedding source for the audio branch.",
    )

    audio_text_conditions_dir: str = Field(
        default="conditions_audio_local_only",
        description="Directory name for independently encoded audio-local text embeddings.",
    )

    mask_global_audio_text_conditioning: bool = Field(
        default=False,
        description=(
            "Mask the global audio-text token range while retaining local utterance tokens. "
            "This prevents global voice descriptions from bypassing reference-audio identity conditioning."
        ),
    )

    use_negative_ref_positions: bool = Field(
        default=True,
        description="Shift reference audio positions before target audio positions.",
    )

    mask_reference_from_text_attention: bool = Field(
        default=True,
        description="Block reference audio queries from attending target text.",
    )

    skip_av_cross_attention: bool = Field(
        default=True,
        description="Train audio/text/ref path without audio-video cross-attention variables.",
    )

    video_loss_weight: float = Field(
        default=0.0,
        description="Weight for video loss. Set to 0 for audio-only ref training.",
        ge=0.0,
    )

    audio_loss_weight: float = Field(
        default=1.0,
        description="Weight for audio loss.",
        ge=0.0,
    )

    ref_loss_tokens: Literal["none"] = Field(
        default="none",
        description="Reference audio is conditioning only; kept explicit to avoid accidental ref loss.",
    )

    dense_reference_audio: bool = Field(
        default=False,
        description="Compact visible reference VAE tokens into a dense per-sample reference sequence.",
    )

    reference_min_visible_tokens: int = Field(
        default=0,
        description="Minimum visible reference tokens required when dense_reference_audio=True.",
        ge=0,
    )

    reference_max_visible_tokens: int = Field(
        default=0,
        description="Cap visible reference tokens after the minimum-visible gate. 0 keeps all visible tokens.",
        ge=0,
    )

    reference_random_drop_min_ratio: float = Field(
        default=0.0,
        description="Minimum random drop ratio applied to visible reference tokens at train time.",
        ge=0.0,
        le=1.0,
    )

    reference_random_drop_max_ratio: float = Field(
        default=0.0,
        description=(
            "Maximum random drop ratio applied to visible reference tokens at train time. "
            "The implementation preserves reference_min_visible_tokens whenever possible."
        ),
        ge=0.0,
        le=1.0,
    )

    reference_full_drop_prob: float = Field(
        default=0.0,
        description=(
            "Probability of dropping the entire reference condition for a training sample. "
            "This keeps the sequence shape stable but masks all reference keys."
        ),
        ge=0.0,
        le=1.0,
    )

    reference_self_attention_mode: Literal["padding", "clean", "speaker_routed"] = Field(
        default="padding",
        description=(
            "Self-attention mask for dense reference IC tokens. 'padding' only masks invalid ref keys; "
            "'clean' also blocks ref queries from target keys; 'speaker_routed' additionally lets only "
            "each target character read the matching role-indexed reference keys."
        ),
    )

    audio_loss_mask_mode: Literal["all", "character1"] = Field(
        default="all",
        description="Target audio loss region. V32 uses character1 to focus speaker-reference learning.",
    )

    max_audio_speakers: int = Field(
        default=3,
        description="Maximum character id used when building target speaker ids for audio loss masks.",
        ge=1,
    )


class AudioRefOnlyICStrategy(TrainingStrategy):
    """ID-LoRA-style clean-reference audio IC strategy."""

    config: AudioRefOnlyICConfig

    def __init__(self, config: AudioRefOnlyICConfig):
        super().__init__(config)

    @property
    def requires_audio(self) -> bool:
        return True

    def get_data_sources(self) -> dict[str, str]:
        audio_latents_dir = self.config.audio_latents_dir
        reference_audio_latents_dirs = [
            self.config.reference_audio_latents_dir,
            *self.config.additional_reference_audio_latents_dirs,
        ]
        if len(reference_audio_latents_dirs) > self.config.max_audio_speakers:
            raise ValueError(
                "Configured reference directories exceed max_audio_speakers: "
                f"{len(reference_audio_latents_dirs)} > {self.config.max_audio_speakers}"
            )
        if len(set(reference_audio_latents_dirs)) != len(reference_audio_latents_dirs):
            raise ValueError("Reference audio latent directories must be unique")
        sources = {
            "latents": "latents",
            "conditions": "conditions",
            audio_latents_dir: "audio_latents",
        }
        for role_index, reference_audio_latents_dir in enumerate(reference_audio_latents_dirs, start=1):
            if reference_audio_latents_dir == audio_latents_dir:
                if role_index == 1:
                    continue
                raise ValueError("Additional reference audio directories cannot reuse target audio_latents_dir")
            output_key = "ref_audio_latents" if role_index == 1 else f"ref_audio_latents_{role_index}"
            sources[reference_audio_latents_dir] = output_key
        if self.config.use_audio_text_local_only_embeddings:
            sources[self.config.audio_text_conditions_dir] = "audio_text_conditions"
        return sources

    def prepare_training_inputs(
        self,
        batch: dict[str, Any],
        timestep_sampler: TimestepSampler,
    ) -> ModelInputs:
        latents = batch["latents"]
        video_latents_raw = latents["latents"]
        num_frames = latents["num_frames"][0].item()
        height = latents["height"][0].item()
        width = latents["width"][0].item()

        fps = latents.get("fps", None)
        if fps is not None and not torch.all(fps == fps[0]):
            logger.warning(
                "Different FPS values found in the batch. Found: %s, using the first one: %s",
                fps.tolist(),
                fps[0].item(),
            )
        fps = fps[0].item() if fps is not None else DEFAULT_FPS

        conditions = batch["conditions"]
        video_prompt_embeds = conditions["video_prompt_embeds"]
        audio_prompt_embeds = conditions["audio_prompt_embeds"]
        prompt_attention_mask = conditions["prompt_attention_mask"]
        audio_prompt_attention_mask = conditions.get("audio_prompt_attention_mask", prompt_attention_mask)
        if self.config.mask_global_audio_text_conditioning:
            audio_text_global_range = batch.get("audio_text_global_range")
            if audio_text_global_range is None:
                raise ValueError(
                    "mask_global_audio_text_conditioning=True requires audio_text_global_range"
                )
            audio_prompt_attention_mask = self._mask_global_audio_text_tokens(
                prompt_attention_mask=audio_prompt_attention_mask,
                global_range=audio_text_global_range,
            )

        batch_size = video_latents_raw.shape[0]
        device = video_latents_raw.device
        dtype = video_latents_raw.dtype

        video_latents_patchified = self._video_patchifier.patchify(video_latents_raw)
        sigmas = timestep_sampler.sample_for(video_latents_patchified)
        video_seq_len = video_latents_patchified.shape[1]
        sigmas_expanded = sigmas.view(-1, 1, 1)

        video_modality: Modality | None = None
        video_targets: Tensor | None = None
        video_loss_mask: Tensor | None = None
        if self.config.video_loss_weight > 0.0:
            video_conditioning_mask = self._create_first_frame_conditioning_mask(
                batch_size=batch_size,
                sequence_length=video_seq_len,
                height=height,
                width=width,
                device=device,
                first_frame_conditioning_p=self.config.first_frame_conditioning_p,
            )
            video_noise = torch.randn_like(video_latents_patchified)
            noisy_video = (1 - sigmas_expanded) * video_latents_patchified + sigmas_expanded * video_noise
            noisy_video = torch.where(
                video_conditioning_mask.unsqueeze(-1),
                video_latents_patchified,
                noisy_video,
            )
            video_targets = video_noise - video_latents_patchified
            video_timesteps = self._create_per_token_timesteps(video_conditioning_mask, sigmas.squeeze())
            video_positions = self._get_video_positions(
                num_frames=num_frames,
                height=height,
                width=width,
                batch_size=batch_size,
                fps=fps,
                device=device,
                dtype=dtype,
            )
            video_modality = Modality(
                enabled=True,
                sigma=sigmas,
                latent=noisy_video,
                timesteps=video_timesteps,
                positions=video_positions,
                context=video_prompt_embeds,
                context_mask=prompt_attention_mask,
            )
            video_loss_mask = ~video_conditioning_mask

        audio_data = batch["audio_latents"]
        target_audio_latents = self._audio_source_to_tokens(audio_data, source_name="audio_latents")
        reference_source_count = 1 + len(self.config.additional_reference_audio_latents_dirs)
        ref_audio_blocks: list[Tensor] = []
        ref_audio_masks: list[Tensor | None] = []
        ref_audio_role_blocks: list[Tensor] = []
        for role_id in range(1, reference_source_count + 1):
            source_name = "ref_audio_latents" if role_id == 1 else f"ref_audio_latents_{role_id}"
            ref_audio_data = batch.get(source_name, audio_data if role_id == 1 else None)
            if ref_audio_data is None:
                raise KeyError(f"Missing configured reference source {source_name!r}")
            ref_audio_latents, ref_audio_mask = self._prepare_reference_audio(
                ref_audio_data,
                source_name=source_name,
                device=device,
            )
            ref_audio_blocks.append(ref_audio_latents)
            ref_audio_masks.append(ref_audio_mask)
            ref_audio_role_blocks.append(
                torch.full(
                    ref_audio_latents.shape[:2],
                    role_id,
                    dtype=torch.long,
                    device=device,
                )
            )

        ref_audio_latents = torch.cat(ref_audio_blocks, dim=1)
        ref_audio_speaker_ids = torch.cat(ref_audio_role_blocks, dim=1)
        ref_audio_mask: Tensor | None = None
        needs_ref_mask = (
            any(mask is not None for mask in ref_audio_masks)
            or self.config.reference_self_attention_mode == "speaker_routed"
        )
        if needs_ref_mask:
            normalized_masks = [
                mask
                if mask is not None
                else torch.ones(block.shape[:2], dtype=torch.bool, device=device)
                for block, mask in zip(ref_audio_blocks, ref_audio_masks, strict=True)
            ]
            ref_audio_mask = torch.cat(normalized_masks, dim=1)

        ref_audio_seq_len = ref_audio_latents.shape[1]
        target_audio_seq_len = target_audio_latents.shape[1]
        target_speaker_ids: Tensor | None = None
        needs_target_speaker_ids = (
            self.config.audio_loss_mask_mode == "character1"
            or self.config.reference_self_attention_mode == "speaker_routed"
        )
        if needs_target_speaker_ids:
            target_speaker_ids = build_batched_active_speaker_ids(
                batch.get("audio_segments", [[] for _ in range(batch_size)]),
                audio_seq_len=target_audio_seq_len,
                device=device,
                max_speakers=self.config.max_audio_speakers,
            )

        audio_noise = torch.randn_like(target_audio_latents)
        noisy_target_audio = (1 - sigmas_expanded) * target_audio_latents + sigmas_expanded * audio_noise
        audio_targets = audio_noise - target_audio_latents

        ref_conditioning_mask = torch.ones(
            batch_size,
            ref_audio_seq_len,
            dtype=torch.bool,
            device=device,
        )
        target_conditioning_mask = torch.zeros(
            batch_size,
            target_audio_seq_len,
            dtype=torch.bool,
            device=device,
        )
        audio_conditioning_mask = torch.cat([ref_conditioning_mask, target_conditioning_mask], dim=1)
        combined_audio = torch.cat([ref_audio_latents, noisy_target_audio], dim=1)
        audio_timesteps = self._create_per_token_timesteps(audio_conditioning_mask, sigmas.squeeze())

        ref_audio_position_blocks = []
        for ref_audio_block in ref_audio_blocks:
            position_factory = (
                self._get_negative_audio_positions
                if self.config.use_negative_ref_positions
                else self._get_audio_positions
            )
            ref_audio_position_blocks.append(
                position_factory(
                    num_time_steps=ref_audio_block.shape[1],
                    batch_size=batch_size,
                    device=device,
                    dtype=dtype,
                )
            )
        ref_audio_positions = torch.cat(ref_audio_position_blocks, dim=2)
        target_audio_positions = self._get_audio_positions(
            num_time_steps=target_audio_seq_len,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )
        audio_positions = torch.cat([ref_audio_positions, target_audio_positions], dim=2)
        audio_self_attention_mask = None
        if ref_audio_mask is not None:
            audio_self_attention_mask = self._create_ref_padding_self_attention_mask(
                ref_key_mask=ref_audio_mask,
                target_audio_seq_len=target_audio_seq_len,
                device=device,
                mode=self.config.reference_self_attention_mode,
                target_speaker_ids=target_speaker_ids,
                ref_speaker_ids=ref_audio_speaker_ids,
            )

        if self.config.mask_reference_from_text_attention:
            audio_context_mask = self._create_text_attention_mask_for_audio(
                ref_audio_seq_len=ref_audio_seq_len,
                target_audio_seq_len=target_audio_seq_len,
                text_seq_len=audio_prompt_embeds.shape[1],
                prompt_attention_mask=audio_prompt_attention_mask,
                batch_size=batch_size,
                device=device,
                dtype=dtype,
            )
        else:
            audio_context_mask = audio_prompt_attention_mask

        audio_modality = Modality(
            enabled=True,
            sigma=sigmas,
            latent=combined_audio,
            timesteps=audio_timesteps,
            positions=audio_positions,
            context=audio_prompt_embeds,
            context_mask=audio_context_mask,
            attention_mask=audio_self_attention_mask,
        )

        target_loss_mask = torch.ones(batch_size, target_audio_seq_len, dtype=torch.bool, device=device)
        if self.config.audio_loss_mask_mode == "character1":
            if target_speaker_ids is None:
                raise RuntimeError("target_speaker_ids should have been built for character1 audio loss")
            target_loss_mask = target_speaker_ids == 1
        audio_loss_mask = torch.cat(
            [
                torch.zeros(batch_size, ref_audio_seq_len, dtype=torch.bool, device=device),
                target_loss_mask,
            ],
            dim=1,
        )

        return ModelInputs(
            video=video_modality,
            audio=audio_modality,
            video_targets=video_targets,
            audio_targets=audio_targets,
            video_loss_mask=video_loss_mask,
            audio_loss_mask=audio_loss_mask,
            ref_seq_len=ref_audio_seq_len,
        )

    @staticmethod
    def _mask_global_audio_text_tokens(
        prompt_attention_mask: Tensor,
        global_range: Tensor,
    ) -> Tensor:
        mask = prompt_attention_mask.clone()
        ranges = global_range
        if ranges.ndim == 1:
            ranges = ranges[None, :].expand(mask.shape[0], -1)
        if ranges.shape != (mask.shape[0], 2):
            raise ValueError(
                f"global_range must have shape ({mask.shape[0]}, 2), got {tuple(ranges.shape)}"
            )
        for batch_idx in range(mask.shape[0]):
            start = int(ranges[batch_idx, 0].item())
            end = int(ranges[batch_idx, 1].item())
            if start < 0 or end < start or end > mask.shape[-1]:
                raise ValueError(
                    f"Invalid global audio-text range ({start}, {end}) for text length {mask.shape[-1]}"
                )
            if end > start:
                mask[batch_idx, start:end] = 0
        return mask

    def compute_loss(
        self,
        video_pred: Tensor | None,
        audio_pred: Tensor | None,
        inputs: ModelInputs,
    ) -> Tensor:
        device = audio_pred.device if audio_pred is not None else video_pred.device
        video_loss = torch.tensor(0.0, device=device)
        if (
            self.config.video_loss_weight > 0.0
            and video_pred is not None
            and inputs.video_targets is not None
            and inputs.video_loss_mask is not None
        ):
            raw_video_loss = (video_pred - inputs.video_targets).pow(2)
            video_loss_mask = inputs.video_loss_mask.unsqueeze(-1).to(device=raw_video_loss.device, dtype=raw_video_loss.dtype)
            denom = (video_loss_mask.sum() * raw_video_loss.shape[-1]).clamp_min(1.0)
            video_loss = raw_video_loss.mul(video_loss_mask).sum() / denom

        if audio_pred is None or inputs.audio_targets is None or inputs.ref_seq_len is None:
            return self.config.video_loss_weight * video_loss

        target_audio_pred = audio_pred[:, inputs.ref_seq_len :, :]
        audio_loss = (target_audio_pred - inputs.audio_targets).pow(2)
        if inputs.audio_loss_mask is not None:
            target_audio_loss_mask = inputs.audio_loss_mask[:, inputs.ref_seq_len :].unsqueeze(-1)
            target_audio_loss_mask = target_audio_loss_mask.to(device=audio_loss.device, dtype=audio_loss.dtype)
            denom = (target_audio_loss_mask.sum() * audio_loss.shape[-1]).clamp_min(1.0)
            audio_loss = audio_loss.mul(target_audio_loss_mask).sum() / denom
        else:
            audio_loss = audio_loss.mean()
        total_loss = self.config.video_loss_weight * video_loss + self.config.audio_loss_weight * audio_loss
        print(
            f"video_loss: {video_loss.item():.6f} (w={self.config.video_loss_weight}), "
            f"audio_loss: {audio_loss.item():.6f} (w={self.config.audio_loss_weight}), "
            f"total_loss: {total_loss.item():.6f}"
        )
        return total_loss

    def _get_negative_audio_positions(
        self,
        num_time_steps: int,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        positions = self._get_audio_positions(
            num_time_steps=num_time_steps,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )
        time_per_latent = (
            self._audio_patchifier.hop_length
            * self._audio_patchifier.audio_latent_downsample_factor
            / self._audio_patchifier.sample_rate
        )
        audio_duration = positions[:, :, -1, 1].max().item()
        return positions - audio_duration - time_per_latent

    def _audio_source_to_tokens(self, data: dict[str, Tensor], source_name: str) -> Tensor:
        if "latents" in data:
            latents = data["latents"]
            if latents.ndim == 3:
                latents = latents.unsqueeze(0)
            if latents.ndim != 4:
                raise ValueError(f"{source_name}.latents must be [C,T,F] or [B,C,T,F], got {tuple(latents.shape)}")
            return self._audio_patchifier.patchify(latents)

        if "tokens" in data:
            tokens = data["tokens"]
            if tokens.ndim == 2:
                tokens = tokens.unsqueeze(0)
            if tokens.ndim != 3:
                raise ValueError(f"{source_name}.tokens must be [T,C] or [B,T,C], got {tuple(tokens.shape)}")
            return tokens

        raise KeyError(f"{source_name} must contain either 'latents' or 'tokens'")

    def _prepare_reference_audio(
        self,
        ref_audio_data: dict[str, Tensor],
        *,
        source_name: str,
        device: torch.device,
    ) -> tuple[Tensor, Tensor | None]:
        ref_audio_latents = self._audio_source_to_tokens(ref_audio_data, source_name=source_name)
        ref_audio_mask: Tensor | None = None
        if self.config.dense_reference_audio:
            ref_audio_mask = self._reference_visible_mask(
                ref_audio_data,
                target_len=ref_audio_latents.shape[1],
                device=device,
            )
            ref_audio_mask = self._drop_short_reference(ref_audio_mask)
            ref_audio_mask = self._apply_reference_random_drop(ref_audio_mask)
            ref_audio_mask = self._cap_reference_visible_tokens(ref_audio_mask)
            ref_audio_latents, ref_audio_mask = self._compact_reference_tokens(
                ref_audio_latents,
                ref_audio_mask,
            )
        elif (
            self.config.reference_min_visible_tokens > 0
            or self.config.reference_max_visible_tokens > 0
            or self.config.reference_random_drop_max_ratio > 0.0
        ):
            ref_audio_mask = self._reference_visible_mask(
                ref_audio_data,
                target_len=ref_audio_latents.shape[1],
                device=device,
            )
            ref_audio_mask = self._drop_short_reference(ref_audio_mask)
            ref_audio_mask = self._apply_reference_random_drop(ref_audio_mask)
            ref_audio_mask = self._cap_reference_visible_tokens(ref_audio_mask)
            ref_audio_latents = ref_audio_latents * ref_audio_mask[:, :, None].to(
                dtype=ref_audio_latents.dtype
            )

        return self._apply_reference_full_drop(
            ref_audio_latents=ref_audio_latents,
            ref_audio_mask=ref_audio_mask,
        )

    def _reference_visible_mask(self, data: dict[str, Tensor], target_len: int, device: torch.device) -> Tensor:
        token_mask = data.get("token_mask")
        if token_mask is None:
            token_mask = torch.ones(data["latents"].shape[-2], dtype=torch.bool)
        if token_mask.ndim == 1:
            token_mask = token_mask.unsqueeze(0)
        token_mask = token_mask.to(device=device).bool()
        if token_mask.shape[1] != target_len:
            token_mask = torch.nn.functional.interpolate(
                token_mask[:, None].float(),
                size=target_len,
                mode="nearest",
            ).squeeze(1).bool()
        return token_mask

    def _drop_short_reference(self, visible_ref: Tensor) -> Tensor:
        min_visible = int(self.config.reference_min_visible_tokens)
        if min_visible <= 0:
            return visible_ref
        keep_ref = visible_ref.flatten(1).sum(dim=1) >= min_visible
        return visible_ref & keep_ref[:, None]

    def _cap_reference_visible_tokens(self, visible_ref: Tensor) -> Tensor:
        max_visible = int(self.config.reference_max_visible_tokens)
        if max_visible <= 0:
            return visible_ref
        capped = torch.zeros_like(visible_ref)
        for batch_idx in range(visible_ref.shape[0]):
            visible_idx = visible_ref[batch_idx].nonzero(as_tuple=False).flatten()
            num_visible = int(visible_idx.numel())
            if num_visible <= max_visible:
                capped[batch_idx, visible_idx] = True
                continue
            start = int(torch.randint(0, num_visible - max_visible + 1, (1,), device=visible_ref.device).item())
            capped[batch_idx, visible_idx[start : start + max_visible]] = True
        return capped

    def _apply_reference_random_drop(self, visible_ref: Tensor) -> Tensor:
        min_ratio = float(self.config.reference_random_drop_min_ratio)
        max_ratio = float(self.config.reference_random_drop_max_ratio)
        if max_ratio <= 0.0:
            return visible_ref
        if min_ratio > max_ratio:
            raise ValueError(
                f"reference_random_drop_min_ratio={min_ratio} must be <= max={max_ratio}"
            )

        min_visible = int(self.config.reference_min_visible_tokens)
        dropped = visible_ref.clone()
        for batch_idx in range(visible_ref.shape[0]):
            visible_idx = visible_ref[batch_idx].nonzero(as_tuple=False).flatten()
            count = int(visible_idx.numel())
            if count <= 0:
                continue
            ratio = float(
                torch.empty((), device=visible_ref.device).uniform_(min_ratio, max_ratio).item()
            )
            requested_drop = int(count * ratio)
            max_drop = max(0, count - min_visible) if min_visible > 0 else count
            drop_count = min(requested_drop, max_drop)
            if drop_count <= 0:
                continue
            order = torch.randperm(count, device=visible_ref.device)
            drop_idx = visible_idx[order[:drop_count]]
            dropped[batch_idx, drop_idx] = False
        return dropped

    def _apply_reference_full_drop(
        self,
        ref_audio_latents: Tensor,
        ref_audio_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        drop_prob = float(self.config.reference_full_drop_prob)
        if drop_prob <= 0.0:
            return ref_audio_latents, ref_audio_mask

        batch_size, ref_seq_len = ref_audio_latents.shape[:2]
        drop_ref = torch.rand(batch_size, device=ref_audio_latents.device) < drop_prob
        if not bool(drop_ref.any().item()):
            return ref_audio_latents, ref_audio_mask

        ref_audio_latents = ref_audio_latents.clone()
        ref_audio_latents[drop_ref] = 0

        if ref_audio_mask is None:
            ref_audio_mask = torch.ones(
                batch_size,
                ref_seq_len,
                dtype=torch.bool,
                device=ref_audio_latents.device,
            )
        else:
            ref_audio_mask = ref_audio_mask.clone()
        ref_audio_mask[drop_ref] = False
        return ref_audio_latents, ref_audio_mask

    @staticmethod
    def _compact_reference_tokens(tokens: Tensor, visible_ref: Tensor) -> tuple[Tensor, Tensor]:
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

    @staticmethod
    def _create_ref_padding_self_attention_mask(
        ref_key_mask: Tensor,
        target_audio_seq_len: int,
        device: torch.device,
        mode: str = "padding",
        target_speaker_ids: Tensor | None = None,
        ref_speaker_ids: Tensor | None = None,
    ) -> Tensor:
        batch_size, ref_len = ref_key_mask.shape
        total_len = ref_len + target_audio_seq_len
        full_mask = torch.ones(batch_size, total_len, total_len, dtype=torch.bool, device=device)
        ref_key_mask = ref_key_mask.to(device=device).bool()
        full_mask[:, :, :ref_len] = ref_key_mask[:, None, :]
        if mode in {"clean", "speaker_routed"}:
            full_mask[:, :ref_len, ref_len:] = False
        elif mode != "padding":
            raise ValueError(f"Unknown reference_self_attention_mode={mode!r}")
        if mode == "speaker_routed":
            if target_speaker_ids is None:
                raise ValueError("speaker_routed reference self-attention requires target_speaker_ids")
            target_speaker_ids = target_speaker_ids.to(device=device)
            if ref_speaker_ids is None:
                ref_speaker_ids = torch.ones(
                    batch_size,
                    ref_len,
                    dtype=target_speaker_ids.dtype,
                    device=device,
                )
            else:
                ref_speaker_ids = ref_speaker_ids.to(device=device)
            if ref_speaker_ids.shape != (batch_size, ref_len):
                raise ValueError(
                    "ref_speaker_ids must match ref_key_mask shape: "
                    f"{tuple(ref_speaker_ids.shape)} != {(batch_size, ref_len)}"
                )
            same_ref_role = ref_speaker_ids[:, :, None] == ref_speaker_ids[:, None, :]
            full_mask[:, :ref_len, :ref_len] &= same_ref_role
            target_can_read_ref = target_speaker_ids[:, :, None] == ref_speaker_ids[:, None, :]
            full_mask[:, ref_len:, :ref_len] &= target_can_read_ref
        return full_mask

    @staticmethod
    def _create_text_attention_mask_for_audio(
        ref_audio_seq_len: int,
        target_audio_seq_len: int,
        text_seq_len: int,
        prompt_attention_mask: Tensor,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        audio_seq_len = ref_audio_seq_len + target_audio_seq_len
        text_mask = prompt_attention_mask.to(device=device)
        text_mask_float = (1 - text_mask.float()) * torch.finfo(dtype).min
        text_mask_float = text_mask_float[:, None, None, :].expand(
            batch_size,
            1,
            audio_seq_len,
            text_seq_len,
        )
        text_attention_mask = text_mask_float.clone()
        text_attention_mask[:, :, :ref_audio_seq_len, :] = torch.finfo(dtype).min
        return text_attention_mask.to(dtype=dtype)
