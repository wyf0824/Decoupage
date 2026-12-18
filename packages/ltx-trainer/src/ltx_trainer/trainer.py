# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
import os
import time
import warnings
from dataclasses import replace as dataclass_replace
from pathlib import Path
from typing import Callable

import torch
import torch.distributed as dist
import wandb
import yaml
from accelerate import Accelerator, DistributedType
from accelerate.utils import set_seed
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils import ModulesToSaveWrapper
from pydantic import BaseModel
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    LinearLR,
    LRScheduler,
    PolynomialLR,
    StepLR,
)
from torch.utils.data import DataLoader
from torchvision.transforms import functional as F  # noqa: N812

from ltx_core.text_encoders.gemma import convert_to_additive_mask
from ltx_trainer import logger
from ltx_trainer.config import LtxTrainerConfig
from ltx_trainer.config_display import print_config
from ltx_trainer.datasets import PrecomputedDataset, SegmentedDataset, segmented_collate_fn
from ltx_trainer.gpu_utils import free_gpu_memory, free_gpu_memory_context, get_gpu_memory_gb
from ltx_trainer.hf_hub_utils import push_to_hub
from ltx_trainer.model_loader import load_embeddings_processor, load_text_encoder
from ltx_trainer.model_loader import load_model as load_ltx_model
from ltx_trainer.progress import TrainingProgress
from ltx_trainer.quantization import quantize_model
from ltx_trainer.timestep_samplers import SAMPLERS
from ltx_trainer.training_strategies import get_training_strategy
from ltx_trainer.utils import open_image_as_srgb, save_image
from ltx_trainer.validation_sampler import CachedPromptEmbeddings, GenerationConfig, ValidationSampler
from ltx_trainer.video_utils import read_video, save_video
from ltx_trainer.visible_speaker_conditioning import VISIBLE_ROLE_CHANNELS

# Disable irrelevant warnings from transformers
os.environ["TOKENIZERS_PARALLELISM"] = "true"

# Silence bitsandbytes warnings about casting
warnings.filterwarnings(
    "ignore", message="MatMul8bitLt: inputs will be cast from torch.bfloat16 to float16 during quantization"
)

# Disable progress bars if not main process
IS_MAIN_PROCESS = os.environ.get("RANK", "0") == "0"
if not IS_MAIN_PROCESS:
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()

StepCallback = Callable[[int, int, list[Path]], None]  # (step, total, list[sampled_video_path]) -> None

MEMORY_CHECK_INTERVAL = 200


class TrainingStats(BaseModel):
    """Statistics collected during training"""

    total_time_seconds: float
    steps_per_second: float
    samples_per_second: float
    peak_gpu_memory_gb: float
    global_batch_size: int
    num_processes: int


class LtxvTrainer:
    def __init__(self, trainer_config: LtxTrainerConfig) -> None:
        self._config = trainer_config
        self._setup_accelerator()
        if self._accelerator.is_main_process:
            print_config(trainer_config)
        self._training_strategy = get_training_strategy(self._config.training_strategy)
        self._cached_validation_embeddings = self._load_text_encoder_and_cache_embeddings()
        self._load_models()
        self._collect_trainable_params()
        self._load_checkpoint()
        self._prepare_models_for_training()
        self._dataset = None
        self._global_step = -1
        self._checkpoint_paths = []
        self._init_wandb()

    def train(  # noqa: PLR0912, PLR0915
        self,
        disable_progress_bars: bool = False,
        step_callback: StepCallback | None = None,
    ) -> tuple[Path, TrainingStats]:
        """
        Start the training process.
        Returns:
            Tuple of (saved_model_path, training_stats)
        """
        device = self._accelerator.device
        cfg = self._config
        start_mem = get_gpu_memory_gb(device)

        train_start_time = time.time()

        # Use the same seed for all processes and ensure deterministic operations
        set_seed(cfg.seed)
        logger.debug(f"Process {self._accelerator.process_index} using seed: {cfg.seed}")

        logger.debug(f"Process {self._accelerator.process_index} initializing optimizer")
        self._init_optimizer()
        logger.debug(f"Process {self._accelerator.process_index} initializing dataloader")
        self._init_dataloader()
        logger.debug(f"Process {self._accelerator.process_index} creating dataloader iterator")
        data_iter = iter(self._dataloader)
        logger.debug(f"Process {self._accelerator.process_index} initializing timestep sampler")
        self._init_timestep_sampler()

        # Synchronize all processes after initialization
        logger.debug(f"Process {self._accelerator.process_index} waiting after initialization")
        self._accelerator.wait_for_everyone()

        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

        # Save the training configuration as YAML
        self._save_config()

        logger.info("🚀 Starting training...")

        # Create progress tracking (disabled for non-main processes or when explicitly disabled)
        progress_enabled = IS_MAIN_PROCESS and not disable_progress_bars
        progress = TrainingProgress(
            enabled=progress_enabled,
            total_steps=cfg.optimization.steps,
        )

        if IS_MAIN_PROCESS and disable_progress_bars:
            logger.warning("Progress bars disabled. Intermediate status messages will be logged instead.")

        self._transformer.train()
        self._global_step = 0

        peak_mem_during_training = start_mem

        sampled_videos_paths = None

        with progress:
            # Initial validation before training starts
            if cfg.validation.interval and not cfg.validation.skip_initial_validation:
                sampled_videos_paths = self._sample_videos(progress)
                if IS_MAIN_PROCESS and sampled_videos_paths and self._config.wandb.log_validation_videos:
                    self._log_validation_samples(sampled_videos_paths, cfg.validation.prompts)

            self._accelerator.wait_for_everyone()

            for step in range(cfg.optimization.steps * cfg.optimization.gradient_accumulation_steps):
                # Get next batch, reset the dataloader if needed
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(self._dataloader)
                    batch = next(data_iter)

                step_start_time = time.time()
                with self._accelerator.accumulate(self._transformer):
                    is_optimization_step = (step + 1) % cfg.optimization.gradient_accumulation_steps == 0
                    if is_optimization_step:
                        self._global_step += 1

                    loss = self._training_step(batch)
                    self._accelerator.backward(loss)

                    if self._global_step == 1 and is_optimization_step:
                        self._verify_visible_speaker_gradient_surface()

                    if self._accelerator.sync_gradients and cfg.optimization.max_grad_norm > 0:
                        self._accelerator.clip_grad_norm_(
                            self._trainable_params,
                            cfg.optimization.max_grad_norm,
                        )

                    self._optimizer.step()
                    self._optimizer.zero_grad()

                    if self._lr_scheduler is not None:
                        self._lr_scheduler.step()

                    # Run validation if needed
                    # All processes participate: prompts are distributed across GPUs
                    if (
                        cfg.validation.interval
                        and self._global_step > 0
                        and self._global_step % cfg.validation.interval == 0
                        and is_optimization_step
                    ):
                        sampled_videos_paths = self._sample_videos(progress)
                        if IS_MAIN_PROCESS and sampled_videos_paths and self._config.wandb.log_validation_videos:
                            self._log_validation_samples(sampled_videos_paths, cfg.validation.prompts)

                    # Save checkpoint if needed
                    if (
                        cfg.checkpoints.interval
                        and self._global_step > 0
                        and self._global_step % cfg.checkpoints.interval == 0
                        and is_optimization_step
                    ):
                        self._save_checkpoint()

                    self._accelerator.wait_for_everyone()

                    # Call step callback if provided
                    if step_callback and is_optimization_step:
                        step_callback(self._global_step, cfg.optimization.steps, sampled_videos_paths)

                    self._accelerator.wait_for_everyone()

                    # Update progress and log metrics
                    current_lr = self._optimizer.param_groups[0]["lr"]
                    step_time = (time.time() - step_start_time) * cfg.optimization.gradient_accumulation_steps

                    progress.update_training(
                        loss=loss.item(),
                        lr=current_lr,
                        step_time=step_time,
                        advance=is_optimization_step,
                    )

                    # Log metrics to W&B (only on main process and optimization steps)
                    if IS_MAIN_PROCESS and is_optimization_step:
                        self._log_metrics(
                            {
                                "train/loss": loss.item(),
                                "train/learning_rate": current_lr,
                                "train/step_time": step_time,
                                "train/global_step": self._global_step,
                            }
                        )

                    # Fallback logging when progress bars are disabled
                    if disable_progress_bars and IS_MAIN_PROCESS and self._global_step % 20 == 0:
                        elapsed = time.time() - train_start_time
                        progress_percentage = self._global_step / cfg.optimization.steps
                        if progress_percentage > 0:
                            total_estimated = elapsed / progress_percentage
                            total_time = f"{total_estimated // 3600:.0f}h {(total_estimated % 3600) // 60:.0f}m"
                        else:
                            total_time = "calculating..."
                        logger.info(
                            f"Step {self._global_step}/{cfg.optimization.steps} - "
                            f"Loss: {loss.item():.4f}, LR: {current_lr:.2e}, "
                            f"Time/Step: {step_time:.2f}s, Total Time: {total_time}",
                        )

                    # Sample GPU memory periodically
                    if step % MEMORY_CHECK_INTERVAL == 0:
                        current_mem = get_gpu_memory_gb(device)
                        peak_mem_during_training = max(peak_mem_during_training, current_mem)

        # Collect final stats
        train_end_time = time.time()
        end_mem = get_gpu_memory_gb(device)
        peak_mem = max(start_mem, end_mem, peak_mem_during_training)

        # Calculate steps/second over entire training
        total_time_seconds = train_end_time - train_start_time
        steps_per_second = cfg.optimization.steps / total_time_seconds

        samples_per_second = steps_per_second * self._accelerator.num_processes * cfg.optimization.batch_size

        stats = TrainingStats(
            total_time_seconds=total_time_seconds,
            steps_per_second=steps_per_second,
            samples_per_second=samples_per_second,
            peak_gpu_memory_gb=peak_mem,
            num_processes=self._accelerator.num_processes,
            global_batch_size=cfg.optimization.batch_size * self._accelerator.num_processes,
        )

        saved_path = self._save_checkpoint()

        if IS_MAIN_PROCESS:
            # Log the training statistics
            self._log_training_stats(stats)

            # Upload artifacts to hub if enabled
            if cfg.hub.push_to_hub:
                push_to_hub(saved_path, sampled_videos_paths, self._config)

            # Log final stats to W&B
            if self._wandb_run is not None:
                self._log_metrics(
                    {
                        "stats/total_time_minutes": stats.total_time_seconds / 60,
                        "stats/steps_per_second": stats.steps_per_second,
                        "stats/samples_per_second": stats.samples_per_second,
                        "stats/peak_gpu_memory_gb": stats.peak_gpu_memory_gb,
                    }
                )
                self._wandb_run.finish()

        self._accelerator.wait_for_everyone()
        self._accelerator.end_training()

        return saved_path, stats

    def _training_step(self, batch: dict[str, dict[str, Tensor]]) -> Tensor:
        """Perform a single training step using the configured strategy."""
        # Apply embedding connectors to transform pre-computed text embeddings
        conditions = batch["conditions"]

        def _features_from(source: dict[str, Tensor]) -> tuple[Tensor, Tensor | None, Tensor]:
            if "video_prompt_embeds" in source:
                return (
                    source["video_prompt_embeds"],
                    source.get("audio_prompt_embeds"),
                    source["prompt_attention_mask"],
                )
            return source["prompt_embeds"], source["prompt_embeds"], source["prompt_attention_mask"]

        def _run_connector_batch(
            video_features: Tensor,
            audio_features: Tensor | None,
            mask: Tensor,
        ) -> tuple[Tensor, Tensor | None, Tensor]:
            additive_mask = convert_to_additive_mask(mask, video_features.dtype)
            batch_size = video_features.shape[0]
            video_embeds_list = []
            audio_embeds_list = []
            attention_mask_list = []

            for i in range(batch_size):
                single_video = video_features[i].unsqueeze(0)
                single_audio = audio_features[i].unsqueeze(0) if audio_features is not None else None
                single_mask = additive_mask[i].unsqueeze(0)
                video_embeds, audio_embeds, attention_mask = self._embeddings_processor.create_embeddings(
                    single_video, single_audio, single_mask
                )
                video_embeds_list.append(video_embeds)
                if audio_embeds is not None:
                    audio_embeds_list.append(audio_embeds)
                attention_mask_list.append(attention_mask)

            video_embeds = torch.cat(video_embeds_list, dim=0)
            audio_embeds = torch.cat(audio_embeds_list, dim=0) if audio_embeds_list else None
            attention_mask = torch.cat(attention_mask_list, dim=0)
            return video_embeds, audio_embeds, attention_mask

        video_features, audio_features, mask = _features_from(conditions)
        video_embeds, audio_embeds, attention_mask = _run_connector_batch(video_features, audio_features, mask)

        audio_text_conditions = batch.get("audio_text_conditions")
        if audio_text_conditions is not None:
            audio_text_video, audio_text_audio, audio_text_mask = _features_from(audio_text_conditions)
            _, audio_text_embeds, audio_text_attention_mask = _run_connector_batch(
                audio_text_video,
                audio_text_audio,
                audio_text_mask,
            )
            if audio_text_embeds is None:
                raise ValueError("audio_text_conditions did not produce audio_prompt_embeds")
            audio_embeds = audio_text_embeds
            conditions["audio_prompt_attention_mask"] = audio_text_attention_mask

        conditions["video_prompt_embeds"] = video_embeds
        conditions["audio_prompt_embeds"] = audio_embeds
        conditions["prompt_attention_mask"] = attention_mask

        # Use strategy to prepare training inputs (returns ModelInputs with Modality objects)
        model_inputs = self._training_strategy.prepare_training_inputs(batch, self._timestep_sampler)
        self._project_audio_ref_concat_tokens_for_loss(model_inputs)

        # Run transformer forward pass with Modality-based interface
        video_pred, audio_pred = self._transformer(
            video=model_inputs.video,
            audio=model_inputs.audio,
            perturbations=None,
        )
        model_inputs.audio_hidden_states = self._find_wrapped_transformer_attr("_last_audio_target_hidden")

        # Use strategy to compute loss
        loss = self._training_strategy.compute_loss(video_pred, audio_pred, model_inputs)

        return loss

    def _project_audio_ref_concat_tokens_for_loss(self, model_inputs) -> None:
        """Project concat ref-audio tokens once so forward and trainer losses see the same dim."""
        audio = model_inputs.audio
        if audio is None or audio.ref_audio_concat_tokens is None:
            return
        tokens = audio.ref_audio_concat_tokens
        if tokens.shape[-1] == audio.latent.shape[-1]:
            return

        conditioner = self._find_audio_ref_prepend_conditioner()
        if conditioner is None:
            if not getattr(self, "_logged_missing_audio_ref_prepend_conditioner", False):
                logger.warning("Could not find audio_ref_prepend_conditioner for ref concat projection")
                self._logged_missing_audio_ref_prepend_conditioner = True
            return

        conditioner_dtype = next(conditioner.parameters()).dtype
        projected_tokens = conditioner(
            tokens.to(device=audio.latent.device, dtype=conditioner_dtype),
            dtype=audio.latent.dtype,
        )
        model_inputs.audio = dataclass_replace(audio, ref_audio_concat_tokens=projected_tokens)

    def _find_audio_ref_prepend_conditioner(self):
        return self._find_wrapped_transformer_attr("audio_ref_prepend_conditioner")

    def _find_wrapped_transformer_attr(self, name: str):
        candidates = [self._transformer]
        seen: set[int] = set()
        while candidates:
            module = candidates.pop(0)
            if module is None or id(module) in seen:
                continue
            seen.add(id(module))
            value = getattr(module, name, None)
            if value is not None:
                return value
            for attr in ("module", "base_model", "model"):
                child = getattr(module, attr, None)
                if child is not None and id(child) not in seen:
                    candidates.append(child)
        return None

    @free_gpu_memory_context(after=True)
    def _load_text_encoder_and_cache_embeddings(self) -> list[CachedPromptEmbeddings] | None:
        """Load text encoder + embeddings processor, compute and cache validation embeddings."""

        # This method:
        #   1. Loads the pure Gemma text encoder on GPU
        #   2. Loads the embeddings processor (feature extractor + connectors)
        #   3. If validation prompts are configured, computes and caches their embeddings
        #   4. Unloads the Gemma model entirely, keeps the embeddings processor for training

        # Determine the correct device for this process
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = torch.device(f"cuda:{local_rank}")

        # Load text encoder (pure Gemma LLM) on GPU
        logger.debug("Loading text encoder...")
        target_device = self._accelerator.device
        text_encoder = load_text_encoder(
            gemma_model_path=self._config.model.text_encoder_path,
            device=target_device,
            dtype=torch.bfloat16,
            load_in_8bit=self._config.acceleration.load_text_encoder_in_8bit,
        )

        # Load embeddings processor (feature extractor + connectors)
        logger.debug("Loading embeddings processor...")
        self._embeddings_processor = load_embeddings_processor(
            checkpoint_path=self._config.model.model_path,
            device=target_device,
            dtype=torch.bfloat16,
        )

        # Cache validation embeddings if prompts are configured
        cached_embeddings = None
        if self._config.validation.prompts:
            logger.info(f"Pre-computing embeddings for {len(self._config.validation.prompts)} validation prompts...")
            cached_embeddings = []
            proc_device = next(self._embeddings_processor.parameters()).device
            with torch.inference_mode():
                for prompt in self._config.validation.prompts:
                    pos_hs, pos_mask = text_encoder.encode(prompt)
                    pos_hs = tuple(h.to(proc_device) for h in pos_hs)
                    pos_mask = pos_mask.to(proc_device)
                    pos_out = self._embeddings_processor.process_hidden_states(pos_hs, pos_mask)

                    neg_hs, neg_mask = text_encoder.encode(self._config.validation.negative_prompt)
                    neg_hs = tuple(h.to(proc_device) for h in neg_hs)
                    neg_mask = neg_mask.to(proc_device)
                    neg_out = self._embeddings_processor.process_hidden_states(neg_hs, neg_mask)

                    cached_embeddings.append(
                        CachedPromptEmbeddings(
                            video_context_positive=pos_out.video_encoding.cpu(),
                            audio_context_positive=pos_out.audio_encoding.cpu(),
                            video_context_negative=neg_out.video_encoding.cpu(),
                            audio_context_negative=(
                                neg_out.audio_encoding.cpu() if neg_out.audio_encoding is not None else None
                            ),
                        )
                    )

        # Unload Gemma model and feature extractor, keep only connectors for training
        del text_encoder
        self._embeddings_processor.feature_extractor = None

        logger.debug("Validation prompt embeddings cached. Gemma model unloaded")
        return cached_embeddings

    def _load_models(self) -> None:
        """Load the LTX-2 model components."""
        # Load audio components if:
        # 1. Training strategy requires audio (training the audio branch), OR
        # 2. Validation is configured to generate audio (even if not training audio)
        load_audio = self._training_strategy.requires_audio or self._config.validation.generate_audio

        # Check if we need VAE encoder (for image or reference video conditioning)
        need_vae_encoder = (
            self._config.validation.images is not None or self._config.validation.reference_videos is not None
        )

        # Load all model components (except text encoder - already handled)
        components = load_ltx_model(
            checkpoint_path=self._config.model.model_path,
            device="cpu",
            dtype=torch.bfloat16,
            with_video_vae_encoder=need_vae_encoder,  # Needed for image conditioning
            with_video_vae_decoder=True,  # Needed for validation sampling
            with_audio_vae_decoder=load_audio,
            with_vocoder=load_audio,
            with_text_encoder=False,  # Text encoder handled separately
        )

        # Extract components
        self._transformer = components.transformer
        self._vae_decoder = components.video_vae_decoder.to(dtype=torch.bfloat16)
        self._vae_encoder = components.video_vae_encoder
        if self._vae_encoder is not None:
            self._vae_encoder = self._vae_encoder.to(dtype=torch.bfloat16)
        self._scheduler = components.scheduler
        self._audio_vae = components.audio_vae_decoder
        self._vocoder = components.vocoder

        # Apply skip_av_cross_attention if configured in training strategy
        skip_av = getattr(self._config.training_strategy, "skip_av_cross_attention", False)
        if skip_av:
            logger.info("Skipping audio-video cross-attention layers during training")
            self._transformer.set_skip_av_cross_attention(True)
        if getattr(self._config.training_strategy, "use_audio_speaker_conditioning", False):
            max_speakers = getattr(self._config.training_strategy, "max_audio_speakers", 8)
            logger.info(f"Enabling audio speaker conditioning with max_speakers={max_speakers}")
            self._transformer.enable_audio_speaker_conditioning(max_speakers=max_speakers)
        if getattr(self._config.training_strategy, "use_audio_av_speaker_conditioning", False):
            max_speakers = getattr(self._config.training_strategy, "max_audio_speakers", 8)
            logger.info(f"Enabling audio AV speaker K/V conditioning with max_speakers={max_speakers}")
            self._transformer.enable_audio_av_speaker_conditioning(max_speakers=max_speakers)
        if self._uses_video_a2v_role_conditioning():
            logger.info("Enabling visible-role conditioning on video A2V queries")
            self._transformer.enable_video_av_visible_speaker_conditioning()
        if getattr(self._config.training_strategy, "use_video_av_visible_speech_conditioning", False):
            logger.info("Enabling scalar visible-speech channel for A2V video queries")
            self._transformer.enable_visible_speech_a2v_conditioning()
        if getattr(self._config.training_strategy, "use_audio_ref_conditioning", False):
            max_speakers = getattr(self._config.training_strategy, "max_audio_speakers", 8)
            mode = getattr(self._config.training_strategy, "audio_ref_conditioning_mode", "additive")
            attention_bias = getattr(self._config.training_strategy, "audio_ref_attention_bias", 0.0)
            mask_schedule = getattr(self._config.training_strategy, "audio_ref_mask_schedule", "none")
            mask_switch_ratio = getattr(self._config.training_strategy, "audio_ref_mask_switch_ratio", 0.5)
            late_cross_speaker_bias = getattr(
                self._config.training_strategy, "audio_ref_late_cross_speaker_bias", -6.0
            )
            logger.info(
                f"Enabling audio ref conditioning with max_speakers={max_speakers}, "
                f"mode={mode}, attention_bias={attention_bias}, mask_schedule={mask_schedule}"
            )
            self._transformer.enable_audio_ref_conditioning(
                max_speakers=max_speakers,
                mode=mode,
                attention_bias=attention_bias,
                mask_schedule=mask_schedule,
                mask_switch_ratio=mask_switch_ratio,
                late_cross_speaker_bias=late_cross_speaker_bias,
            )
        if getattr(self._config.training_strategy, "use_audio_ref_mel_conditioning", False):
            ref_dim = getattr(self._config.training_strategy, "audio_ref_mel_feature_dim", 100)
            init_scale = getattr(self._config.training_strategy, "audio_ref_mel_init_scale", 0.0)
            logger.info(
                f"Enabling audio ref mel prepend conditioning with ref_dim={ref_dim}, init_scale={init_scale}"
            )
            self._transformer.enable_audio_ref_mel_prepend_conditioning(
                ref_dim=ref_dim,
                init_scale=init_scale,
                force=True,
            )
        # Note: self._embeddings_processor was set in _load_text_encoder_and_cache_embeddings

        # Determine initial dtype based on training mode.
        # Note: For FSDP + LoRA, we'll cast to FP32 later in _prepare_models_for_training()
        # after the accelerator is set up, and we can detect FSDP.
        transformer_dtype = torch.bfloat16 if self._config.model.training_mode == "lora" else torch.float32
        self._transformer = self._transformer.to(dtype=transformer_dtype)

        if self._config.acceleration.quantization is not None:
            if self._config.model.training_mode == "full":
                raise ValueError("Quantization is not supported in full training mode.")

            logger.info(f'Quantizing model with "{self._config.acceleration.quantization}". This may take a while...')
            self._transformer = quantize_model(
                self._transformer,
                precision=self._config.acceleration.quantization,
            )

        # Freeze all models. We later unfreeze the transformer based on training mode.
        # Note: embedding_connectors are already frozen (they come from the frozen text encoder)
        self._vae_decoder.requires_grad_(False)
        if self._vae_encoder is not None:
            self._vae_encoder.requires_grad_(False)
        self._transformer.requires_grad_(False)
        if self._audio_vae is not None:
            self._audio_vae.requires_grad_(False)
        if self._vocoder is not None:
            self._vocoder.requires_grad_(False)

    def _collect_trainable_params(self) -> None:
        """Collect trainable parameters based on training mode."""
        if self._config.model.training_mode == "lora":
            # For LoRA training, first set up LoRA layers
            self._setup_lora()
        elif self._config.model.training_mode == "full":
            # For full training, unfreeze all transformer parameters
            self._transformer.requires_grad_(True)
        else:
            raise ValueError(f"Unknown training mode: {self._config.model.training_mode}")

        self._trainable_params = [p for p in self._transformer.parameters() if p.requires_grad]
        logger.debug(f"Trainable params count: {sum(p.numel() for p in self._trainable_params):,}")
        self._verify_visible_speaker_trainable_surface()

    def _uses_video_a2v_role_conditioning(self) -> bool:
        strategy = self._config.training_strategy
        return bool(
            getattr(strategy, "use_video_av_visible_speaker_conditioning", False)
            or getattr(strategy, "use_video_av_visible_role_set_conditioning", False)
        )

    def _visible_speaker_parameter_groups(self) -> dict[str, tuple[str, ...]]:
        role_groups = {
            "a2v": (".audio_to_video_attn.",),
            "audio_role": ("audio_av_speaker_conditioner.",),
            "video_role": ("video_av_speaker_projector.",),
        }
        if getattr(
            self._config.training_strategy,
            "use_video_av_visible_role_set_conditioning",
            False,
        ) and getattr(self._config.lora, "trainable_modules", None):
            return role_groups
        return {
            "video_self": (".attn1.",),
            "video_text": (".attn2.",),
            "video_ffn": (".ff.",),
            "audio_self": (".audio_attn1.",),
            "audio_text": (".audio_attn2.",),
            "audio_ffn": (".audio_ff.",),
            "v2a": (".video_to_audio_attn.",),
            **role_groups,
        }

    def _verify_visible_speaker_trainable_surface(self) -> None:
        if not self._uses_video_a2v_role_conditioning():
            return
        trainable_names = [name for name, param in self._transformer.named_parameters() if param.requires_grad]
        missing = [
            group
            for group, patterns in self._visible_speaker_parameter_groups().items()
            if not any(any(pattern in name for pattern in patterns) for name in trainable_names)
        ]
        if missing:
            raise RuntimeError(f"Visible-speaker training surface is missing trainable groups: {missing}")
        logger.info(
            "Visible-speaker trainable surface verified: %s",
            ", ".join(self._visible_speaker_parameter_groups()),
        )

    def _verify_visible_speaker_gradient_surface(self) -> None:
        if not self._uses_video_a2v_role_conditioning():
            return
        if not IS_MAIN_PROCESS:
            return
        named_parameters = list(self._transformer.named_parameters())
        missing = []
        summary = []
        for group, patterns in self._visible_speaker_parameter_groups().items():
            params = [
                param
                for name, param in named_parameters
                if param.requires_grad and any(pattern in name for pattern in patterns)
            ]
            with_grad = sum(param.grad is not None for param in params)
            grad_sums = [param.grad.detach().float().abs().sum() for param in params if param.grad is not None]
            nonzero = bool(torch.stack(grad_sums).sum().item()) if grad_sums else False
            if params and with_grad == 0:
                missing.append(group)
            summary.append(f"{group}={with_grad}/{len(params)} grads,nonzero={nonzero}")
        if missing:
            raise RuntimeError(f"Visible-speaker first backward is missing gradients for groups: {missing}")
        logger.info("Visible-speaker first-backward audit: %s", "; ".join(summary))

    def _init_timestep_sampler(self) -> None:
        """Initialize the timestep sampler based on the config."""
        sampler_cls = SAMPLERS[self._config.flow_matching.timestep_sampling_mode]
        self._timestep_sampler = sampler_cls(**self._config.flow_matching.timestep_sampling_params)

    def _setup_lora(self) -> None:
        """Configure LoRA adapters for the transformer. Only called in LoRA training mode."""
        logger.debug(f"Adding LoRA adapter with rank {self._config.lora.rank}")
        modules_to_save = []
        if getattr(self._config.training_strategy, "use_audio_speaker_conditioning", False):
            modules_to_save.append("audio_speaker_conditioner")
        if getattr(self._config.training_strategy, "use_audio_av_speaker_conditioning", False):
            modules_to_save.append("audio_av_speaker_conditioner")
        if self._uses_video_a2v_role_conditioning():
            modules_to_save.append("video_av_speaker_projector")
        if getattr(self._config.training_strategy, "use_video_av_visible_speech_conditioning", False):
            modules_to_save.append("visible_speech_a2v_conditioner")
        if getattr(self._config.training_strategy, "use_audio_ref_conditioning", False):
            modules_to_save.append("audio_ref_conditioner")
        if getattr(self._config.training_strategy, "use_audio_ref_mel_conditioning", False):
            modules_to_save.append("audio_ref_prepend_conditioner")
        modules_to_save = list(dict.fromkeys(modules_to_save))
        if not modules_to_save:
            modules_to_save = None
        lora_config = LoraConfig(
            r=self._config.lora.rank,
            lora_alpha=self._config.lora.alpha,
            target_modules=self._config.lora.target_modules,
            lora_dropout=self._config.lora.dropout,
            init_lora_weights=True,
            modules_to_save=modules_to_save,
        )
        # Wrap the transformer with PEFT to add LoRA layers
        # noinspection PyTypeChecker
        self._transformer = get_peft_model(self._transformer, lora_config)
        self._freeze_unused_audio_ref_conditioner_head()
        self._freeze_lora_except_trainable_modules()

    def _freeze_lora_except_trainable_modules(self) -> None:
        """Freeze LoRA/module-to-save params whose names do not match configured substrings."""
        trainable_modules = getattr(self._config.lora, "trainable_modules", None)
        if not trainable_modules:
            return

        frozen_count = 0
        trainable_count = 0
        for name, param in self._transformer.named_parameters():
            if not param.requires_grad:
                continue
            if any(module_name in name for module_name in trainable_modules):
                trainable_count += param.numel()
                continue
            param.requires_grad_(False)
            frozen_count += param.numel()

        logger.info(
            "Frozen LoRA parameters outside trainable_modules=%s "
            "(frozen=%s, still_trainable=%s)",
            trainable_modules,
            f"{frozen_count:,}",
            f"{trainable_count:,}",
        )

    def _freeze_unused_audio_ref_conditioner_head(self) -> None:
        """Avoid DDP unused-parameter errors for inactive ref-conditioning heads."""
        if not getattr(self._config.training_strategy, "use_audio_ref_conditioning", False):
            return

        mode = getattr(self._config.training_strategy, "audio_ref_conditioning_mode", "additive")
        base_model = self._transformer.get_base_model() if hasattr(self._transformer, "get_base_model") else self._transformer
        conditioner = getattr(base_model, "audio_ref_conditioner", None)
        if conditioner is None:
            return
        if isinstance(conditioner, ModulesToSaveWrapper):
            adapter_name = "default"
            active_adapter = getattr(conditioner, "active_adapter", None)
            if isinstance(active_adapter, str):
                adapter_name = active_adapter
            elif isinstance(active_adapter, (list, tuple)) and active_adapter:
                adapter_name = active_adapter[0]
            conditioner = conditioner.modules_to_save[adapter_name]

        if mode == "adaln_zero":
            conditioner.gate.requires_grad_(False)
            conditioner.net.requires_grad_(False)
            conditioner.token_memory.requires_grad_(False)
            conditioner.block_memory.requires_grad_(False)
            conditioner.role_embedding.requires_grad_(False)
            conditioner.sink_token.requires_grad_(False)
            logger.info("Frozen additive/token/block ref-audio heads for adaln_zero conditioning")
        elif mode == "token_cross_attn":
            conditioner.net.requires_grad_(False)
            conditioner.adaln_net.requires_grad_(False)
            conditioner.block_memory.requires_grad_(False)
            logger.info("Frozen additive/AdaLN/block ref-audio heads for token_cross_attn conditioning")
        elif mode in {
            "block_token_cross_attn",
            "speaker_routed_block_token_cross_attn",
            "scheduled_speaker_routed_block_token_cross_attn",
        }:
            conditioner.net.requires_grad_(False)
            conditioner.adaln_net.requires_grad_(False)
            conditioner.token_memory.requires_grad_(False)
            logger.info("Frozen additive/AdaLN/input-token ref-audio heads for speaker-routed block-token conditioning")
        else:
            conditioner.adaln_net.requires_grad_(False)
            conditioner.token_memory.requires_grad_(False)
            conditioner.block_memory.requires_grad_(False)
            conditioner.role_embedding.requires_grad_(False)
            conditioner.sink_token.requires_grad_(False)
            logger.info("Frozen AdaLN/token/block ref-audio heads for additive conditioning")

    def _load_checkpoint(self) -> None:
        """Load checkpoint if specified in config."""
        if not self._config.model.load_checkpoint:
            return

        checkpoint_path = self._find_checkpoint(self._config.model.load_checkpoint)
        if not checkpoint_path:
            logger.warning(f"⚠️ Could not find checkpoint at {self._config.model.load_checkpoint}")
            return

        logger.info(f"📥 Loading checkpoint from {checkpoint_path}")

        if self._config.model.training_mode == "full":
            self._load_full_checkpoint(checkpoint_path)
        else:  # LoRA mode
            self._load_lora_checkpoint(checkpoint_path)

    def _load_full_checkpoint(self, checkpoint_path: Path) -> None:
        """Load full model checkpoint."""
        state_dict = load_file(checkpoint_path)
        self._transformer.load_state_dict(state_dict, strict=True)

        logger.info("✅ Full model checkpoint loaded successfully")

    def _load_lora_checkpoint(self, checkpoint_path: Path) -> None:
        """Load LoRA checkpoint with DDP/FSDP compatibility."""
        state_dict = load_file(checkpoint_path)

        # Adjust layer names to match internal format.
        # (Weights are saved in ComfyUI-compatible format, with "diffusion_model." prefix)
        state_dict = {k.replace("diffusion_model.", "", 1): v for k, v in state_dict.items()}
        if getattr(self._config.training_strategy, "use_audio_speaker_conditioning", False):
            state_dict.update({
                k.replace("audio_speaker_conditioner.", "audio_speaker_conditioner.modules_to_save.default.", 1): v
                for k, v in list(state_dict.items())
                if k.startswith("audio_speaker_conditioner.")
            })
            self._fill_missing_audio_speaker_conditioner_state(state_dict)
        if getattr(self._config.training_strategy, "use_audio_av_speaker_conditioning", False):
            state_dict.update({
                k.replace(
                    "audio_av_speaker_conditioner.",
                    "audio_av_speaker_conditioner.modules_to_save.default.",
                    1,
                ): v
                for k, v in list(state_dict.items())
                if k.startswith("audio_av_speaker_conditioner.")
            })
            self._fill_missing_module_to_save_state(state_dict, "audio_av_speaker_conditioner")
        if self._uses_video_a2v_role_conditioning():
            state_dict.update({
                k.replace(
                    "video_av_speaker_projector.",
                    "video_av_speaker_projector.modules_to_save.default.",
                    1,
                ): v
                for k, v in list(state_dict.items())
                if k.startswith("video_av_speaker_projector.")
            })
            self._fill_missing_module_to_save_state(state_dict, "video_av_speaker_projector")
        if getattr(self._config.training_strategy, "use_video_av_visible_speech_conditioning", False):
            state_dict.update({
                k.replace(
                    "visible_speech_a2v_conditioner.",
                    "visible_speech_a2v_conditioner.modules_to_save.default.",
                    1,
                ): v
                for k, v in list(state_dict.items())
                if k.startswith("visible_speech_a2v_conditioner.")
            })
            self._fill_missing_module_to_save_state(state_dict, "visible_speech_a2v_conditioner")
        if getattr(self._config.training_strategy, "use_audio_ref_conditioning", False):
            state_dict.update({
                k.replace("audio_ref_conditioner.", "audio_ref_conditioner.modules_to_save.default.", 1): v
                for k, v in list(state_dict.items())
                if k.startswith("audio_ref_conditioner.")
            })
            self._fill_missing_module_to_save_state(state_dict, "audio_ref_conditioner")
        if getattr(self._config.training_strategy, "use_audio_ref_mel_conditioning", False):
            state_dict.update({
                k.replace(
                    "audio_ref_prepend_conditioner.",
                    "audio_ref_prepend_conditioner.modules_to_save.default.",
                    1,
                ): v
                for k, v in list(state_dict.items())
                if k.startswith("audio_ref_prepend_conditioner.")
            })
            self._fill_missing_module_to_save_state(state_dict, "audio_ref_prepend_conditioner")

        # Load LoRA weights and verify all weights were loaded
        base_model = self._transformer.get_base_model()
        set_peft_model_state_dict(base_model, state_dict)

        logger.info("✅ LoRA checkpoint loaded successfully")

    def _fill_missing_audio_speaker_conditioner_state(self, state_dict: dict[str, Tensor]) -> None:
        """Backfill new speaker-conditioner weights when warm-starting from old LoRA checkpoints."""
        self._fill_missing_module_to_save_state(state_dict, "audio_speaker_conditioner")

    def _fill_missing_module_to_save_state(self, state_dict: dict[str, Tensor], module_name: str) -> None:
        """Backfill newly added modules_to_save weights when warm-starting old LoRA checkpoints."""
        base_model = self._transformer.get_base_model()
        conditioner = getattr(base_model, module_name, None)
        if conditioner is None:
            return

        if isinstance(conditioner, ModulesToSaveWrapper):
            adapter_name = "default"
            active_adapter = getattr(conditioner, "active_adapter", None)
            if isinstance(active_adapter, str):
                adapter_name = active_adapter
            elif isinstance(active_adapter, (list, tuple)) and active_adapter:
                adapter_name = active_adapter[0]
            conditioner = conditioner.modules_to_save[adapter_name]

        missing_keys = []
        for name, tensor in conditioner.state_dict().items():
            key = f"{module_name}.{name}"
            wrapped_key = f"{module_name}.modules_to_save.default.{name}"
            if key in state_dict or wrapped_key in state_dict:
                continue
            state_dict[key] = tensor.detach().cpu().clone()
            missing_keys.append(key)

        if missing_keys:
            logger.warning(
                f"LoRA checkpoint does not contain {module_name} weights; "
                f"using freshly initialized values for {missing_keys}"
            )

    def _prepare_models_for_training(self) -> None:
        """Prepare models for training with Accelerate."""

        # For FSDP + LoRA: Cast entire model to FP32.
        # FSDP requires uniform dtype across all parameters in wrapped modules.
        # In LoRA mode, PEFT creates LoRA params in FP32 while base model is BF16.
        # We cast the base model to FP32 to match the LoRA params.
        if self._accelerator.distributed_type == DistributedType.FSDP and self._config.model.training_mode == "lora":
            logger.debug("FSDP: casting transformer to FP32 for uniform dtype")
            self._transformer = self._transformer.to(dtype=torch.float32)

        # Enable gradient checkpointing if requested
        # For PeftModel, we need to access the underlying base model
        transformer = (
            self._transformer.get_base_model() if hasattr(self._transformer, "get_base_model") else self._transformer
        )

        transformer.set_gradient_checkpointing(self._config.optimization.enable_gradient_checkpointing)

        # Keep frozen models on CPU for memory efficiency
        self._vae_decoder = self._vae_decoder.to("cpu")
        if self._vae_encoder is not None:
            self._vae_encoder = self._vae_encoder.to("cpu")

        # Embedding connectors are already on GPU from _load_text_encoder_and_cache_embeddings
        # on the local rank's GPU in _load_text_encoder_and_cache_embeddings, but ensure they're
        # on the right device after accelerator setup)
        self._embeddings_processor.to(self._accelerator.device)

        # noinspection PyTypeChecker
        self._transformer = self._accelerator.prepare(self._transformer)

        # Log GPU memory usage after model preparation
        vram_usage_gb = torch.cuda.memory_allocated() / 1024**3
        logger.debug(f"GPU memory usage after models preparation: {vram_usage_gb:.2f} GB")

    @staticmethod
    def _find_checkpoint(checkpoint_path: str | Path) -> Path | None:
        """Find the checkpoint file to load, handling both file and directory paths."""
        checkpoint_path = Path(checkpoint_path)

        if checkpoint_path.is_file():
            if not checkpoint_path.suffix == ".safetensors":
                raise ValueError(f"Checkpoint file must have a .safetensors extension: {checkpoint_path}")
            return checkpoint_path

        if checkpoint_path.is_dir():
            # Look for checkpoint files in the directory
            checkpoints = list(checkpoint_path.rglob("*step_*.safetensors"))

            if not checkpoints:
                return None

            # Sort by step number and return the latest
            def _get_step_num(p: Path) -> int:
                try:
                    return int(p.stem.split("step_")[1])
                except (IndexError, ValueError):
                    return -1

            latest = max(checkpoints, key=_get_step_num)
            return latest

        else:
            raise ValueError(f"Invalid checkpoint path: {checkpoint_path}. Must be a file or directory.")

    def _init_dataloader(self) -> None:
        """Initialize the training data loader using the strategy's data sources."""
        if self._dataset is None:
            # Get data sources from the training strategy
            data_sources = self._training_strategy.get_data_sources()
            shot_selection = self._config.data.shot_selection

            if shot_selection in ("random", "first", "all", "multi"):
                strategy_cfg = self._config.training_strategy
                require_shots = (
                    getattr(strategy_cfg, "use_shot_sparse_attention", False)
                    or getattr(strategy_cfg, "use_sparse_self_attention", False)
                    or bool(getattr(strategy_cfg, "use_video_sparse_self_attention", False))
                    or getattr(strategy_cfg, "use_video_first_frame_summary_attention", False)
                    or bool(getattr(strategy_cfg, "use_audio_sparse_self_attention", False))
                    or getattr(strategy_cfg, "use_sparse_cross_attention", False)
                )
                self._dataset = SegmentedDataset(
                    self._config.data.preprocessed_data_root,
                    data_sources=data_sources,
                    shot_selection=shot_selection,
                    include_speech=True,
                    include_sound=True,
                    require_shots=require_shots,
                    ref_audio_metadata_path=getattr(strategy_cfg, "ref_audio_metadata_path", None),
                    max_ref_audio_speakers=getattr(strategy_cfg, "max_audio_speakers", 8),
                    max_ref_audio_tokens=getattr(strategy_cfg, "max_ref_audio_tokens", 64),
                    visible_roles_metadata_path=(
                        getattr(strategy_cfg, "visible_roles_metadata_path", None)
                        if (
                            getattr(strategy_cfg, "use_video_av_visible_speaker_conditioning", False)
                            or getattr(strategy_cfg, "use_video_av_visible_role_set_conditioning", False)
                            or getattr(strategy_cfg, "use_video_av_visible_speech_gate", False)
                            or getattr(strategy_cfg, "use_video_av_visible_speech_conditioning", False)
                        )
                        else None
                    ),
                    max_visible_speakers=(
                        VISIBLE_ROLE_CHANNELS
                        if getattr(strategy_cfg, "use_video_av_visible_role_set_conditioning", False)
                        else getattr(strategy_cfg, "max_audio_speakers", 8)
                    ),
                )
                logger.info(f"Using SegmentedDataset (shot_selection='{shot_selection}')")
            else:
                self._dataset = PrecomputedDataset(
                    self._config.data.preprocessed_data_root,
                    data_sources=data_sources,
                )
                logger.info("Using PrecomputedDataset")

            logger.debug(f"Loaded dataset with {len(self._dataset):,} samples from sources: {list(data_sources)}")

        num_workers = self._config.data.num_dataloader_workers
        use_segmented = isinstance(self._dataset, SegmentedDataset)
        dataloader = DataLoader(
            self._dataset,
            batch_size=self._config.optimization.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=num_workers > 0,
            persistent_workers=num_workers > 0,
            collate_fn=segmented_collate_fn if use_segmented else None,
        )

        self._dataloader = self._accelerator.prepare(dataloader)

    def _init_lora_weights(self) -> None:
        """Initialize LoRA weights for the transformer."""
        logger.debug("Initializing LoRA weights...")
        for _, module in self._transformer.named_modules():
            if isinstance(module, (BaseTunerLayer, ModulesToSaveWrapper)):
                module.reset_lora_parameters(adapter_name="default", init_lora_weights=True)

    def _init_optimizer(self) -> None:
        """Initialize the optimizer and learning rate scheduler."""
        opt_cfg = self._config.optimization

        lr = opt_cfg.learning_rate
        if opt_cfg.optimizer_type == "adamw":
            optimizer = AdamW(self._trainable_params, lr=lr)
        elif opt_cfg.optimizer_type == "adamw8bit":
            # noinspection PyUnresolvedReferences
            from bitsandbytes.optim import AdamW8bit  # noqa: PLC0415

            optimizer = AdamW8bit(self._trainable_params, lr=lr)
        else:
            raise ValueError(f"Unknown optimizer type: {opt_cfg.optimizer_type}")

        # Add scheduler initialization
        lr_scheduler = self._create_scheduler(optimizer)

        # noinspection PyTypeChecker
        self._optimizer, self._lr_scheduler = self._accelerator.prepare(optimizer, lr_scheduler)

    def _create_scheduler(self, optimizer: torch.optim.Optimizer) -> LRScheduler | None:
        """Create learning rate scheduler based on config."""
        scheduler_type = self._config.optimization.scheduler_type
        steps = self._config.optimization.steps
        params = self._config.optimization.scheduler_params or {}

        if scheduler_type is None:
            return None

        if scheduler_type == "linear":
            scheduler = LinearLR(
                optimizer,
                start_factor=params.pop("start_factor", 1.0),
                end_factor=params.pop("end_factor", 0.1),
                total_iters=steps,
                **params,
            )
        elif scheduler_type == "cosine":
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=steps,
                eta_min=params.pop("eta_min", 0),
                **params,
            )
        elif scheduler_type == "cosine_with_restarts":
            scheduler = CosineAnnealingWarmRestarts(
                optimizer,
                T_0=params.pop("T_0", steps // 4),  # First restart cycle length
                T_mult=params.pop("T_mult", 1),  # Multiplicative factor for cycle lengths
                eta_min=params.pop("eta_min", 5e-5),
                **params,
            )
        elif scheduler_type == "polynomial":
            scheduler = PolynomialLR(
                optimizer,
                total_iters=steps,
                power=params.pop("power", 1.0),
                **params,
            )
        elif scheduler_type == "step":
            scheduler = StepLR(
                optimizer,
                step_size=params.pop("step_size", steps // 2),
                gamma=params.pop("gamma", 0.1),
                **params,
            )
        elif scheduler_type == "constant":
            scheduler = None
        else:
            raise ValueError(f"Unknown scheduler type: {scheduler_type}")

        return scheduler

    def _setup_accelerator(self) -> None:
        """Initialize the Accelerator with the appropriate settings."""

        # All distributed setup (DDP/FSDP, number of processes, etc.) is controlled by
        # the user's Accelerate configuration (accelerate config / accelerate launch).
        self._accelerator = Accelerator(
            mixed_precision=self._config.acceleration.mixed_precision_mode,
            gradient_accumulation_steps=self._config.optimization.gradient_accumulation_steps,
        )

        if self._accelerator.num_processes > 1:
            logger.info(
                f"{self._accelerator.distributed_type.value} distributed training enabled "
                f"with {self._accelerator.num_processes} processes"
            )

            local_batch = self._config.optimization.batch_size
            global_batch = self._config.optimization.batch_size * self._accelerator.num_processes
            logger.info(f"Local batch size: {local_batch}, global batch size: {global_batch}")

        # Log torch.compile status from Accelerate's dynamo plugin
        is_compile_enabled = (
            hasattr(self._accelerator.state, "dynamo_plugin") and self._accelerator.state.dynamo_plugin.backend != "NO"
        )
        if is_compile_enabled:
            plugin = self._accelerator.state.dynamo_plugin
            logger.info(f"🔥 torch.compile enabled via Accelerate: backend={plugin.backend}, mode={plugin.mode}")

            if self._accelerator.distributed_type == DistributedType.FSDP:
                logger.warning(
                    "⚠️ FSDP + torch.compile is experimental and may hang on the first training iteration. "
                    "If this occurs, disable torch.compile by removing dynamo_config from your Accelerate config."
                )

        if self._accelerator.distributed_type == DistributedType.FSDP and self._config.acceleration.quantization:
            logger.warning(
                f"FSDP with quantization ({self._config.acceleration.quantization}) may have compatibility issues."
                "Monitor training stability and consider disabling quantization if issues arise."
            )

    @torch.no_grad()
    @free_gpu_memory_context(after=True)
    def _sample_videos(self, progress: TrainingProgress) -> list[Path] | None:
        """Run validation by generating videos from validation prompts.

        In DDP mode, validation prompts are distributed across all GPUs for parallel generation.
        Each GPU generates its assigned subset of prompts, saves results to the shared filesystem,
        and the main process collects all paths after a barrier synchronization.
        When num_prompts < num_processes, extra GPUs skip generation and wait at the barrier.
        """
        use_images = self._config.validation.images is not None
        use_reference_videos = self._config.validation.reference_videos is not None
        generate_audio = self._config.validation.generate_audio
        inference_steps = self._config.validation.inference_steps

        # Zero gradients and free GPU memory to reclaim memory before validation sampling
        self._optimizer.zero_grad(set_to_none=True)
        free_gpu_memory()

        num_prompts = len(self._config.validation.prompts)
        num_processes = self._accelerator.num_processes
        process_index = self._accelerator.process_index

        # Determine which prompts this process should handle.
        # Distribute prompts round-robin across processes.
        # E.g. 8 prompts on 32 GPUs: GPU 0->prompt 0, GPU 1->prompt 1, ..., GPU 7->prompt 7, GPU 8-31->idle
        my_prompt_indices = list(range(process_index, num_prompts, num_processes))

        output_dir = Path(self._config.output_dir) / "samples"
        output_dir.mkdir(exist_ok=True, parents=True)

        width, height, num_frames = self._config.validation.video_dims

        # Only run generation if this process has prompts assigned
        if my_prompt_indices:
            # Start sampling progress tracking
            sampling_ctx = progress.start_sampling(
                num_prompts=len(my_prompt_indices),
                num_steps=inference_steps,
            )

            # Unwrap the DDP model for independent per-GPU inference
            unwrapped_transformer = self._accelerator.unwrap_model(self._transformer)

            # Create validation sampler with unwrapped model
            sampler = ValidationSampler(
                transformer=unwrapped_transformer,
                vae_decoder=self._vae_decoder,
                vae_encoder=self._vae_encoder,
                text_encoder=None,
                audio_decoder=self._audio_vae if generate_audio else None,
                vocoder=self._vocoder if generate_audio else None,
                sampling_context=sampling_ctx,
            )

            for local_idx, prompt_idx in enumerate(my_prompt_indices):
                prompt = self._config.validation.prompts[prompt_idx]

                # Update progress to show current video
                sampling_ctx.start_video(local_idx)

                # Load conditioning image if provided
                condition_image = None
                if use_images:
                    image_path = self._config.validation.images[prompt_idx]
                    image = open_image_as_srgb(image_path)
                    condition_image = F.to_tensor(image)

                # Load reference video if provided (for IC-LoRA)
                reference_video = None
                if use_reference_videos:
                    ref_video_path = self._config.validation.reference_videos[prompt_idx]
                    reference_video, _ = read_video(ref_video_path, max_frames=num_frames)

                # Get cached embeddings for this prompt if available
                cached_embeddings = (
                    self._cached_validation_embeddings[prompt_idx]
                    if self._cached_validation_embeddings is not None
                    else None
                )

                # Create generation config
                gen_config = GenerationConfig(
                    prompt=prompt,
                    negative_prompt=self._config.validation.negative_prompt,
                    height=height,
                    width=width,
                    num_frames=num_frames,
                    frame_rate=self._config.validation.frame_rate,
                    num_inference_steps=inference_steps,
                    guidance_scale=self._config.validation.guidance_scale,
                    seed=self._config.validation.seed,
                    condition_image=condition_image,
                    reference_video=reference_video,
                    reference_downscale_factor=self._config.validation.reference_downscale_factor,
                    generate_audio=generate_audio,
                    include_reference_in_output=self._config.validation.include_reference_in_output,
                    cached_embeddings=cached_embeddings,
                    stg_scale=self._config.validation.stg_scale,
                    stg_blocks=self._config.validation.stg_blocks,
                    stg_mode=self._config.validation.stg_mode,
                )

                # Generate sample
                video, audio = sampler.generate(
                    config=gen_config,
                    device=self._accelerator.device,
                )

                # Save output to shared filesystem (all processes save their own portion)
                ext = "png" if num_frames == 1 else "mp4"
                output_path = output_dir / f"step_{self._global_step:06d}_{prompt_idx + 1}.{ext}"
                if num_frames == 1:
                    save_image(video, output_path)
                else:
                    save_video(
                        video_tensor=video,
                        output_path=output_path,
                        fps=self._config.validation.frame_rate,
                        audio=audio,
                        audio_sample_rate=self._vocoder.output_sampling_rate if audio is not None else None,
                    )

                logger.info(
                    f"[Rank {process_index}] Generated validation sample "
                    f"{prompt_idx + 1}/{num_prompts}: {output_path.name}"
                )

            # Clean up progress tasks
            sampling_ctx.cleanup()

        # Barrier: wait for all processes (including idle ones) to synchronize
        self._accelerator.wait_for_everyone()

        # Main process collects all video paths in the correct prompt order
        video_paths = None
        if IS_MAIN_PROCESS:
            video_paths = []
            for prompt_idx in range(num_prompts):
                ext = "png" if num_frames == 1 else "mp4"
                output_path = output_dir / f"step_{self._global_step:06d}_{prompt_idx + 1}.{ext}"
                if output_path.exists():
                    video_paths.append(output_path)
                else:
                    logger.warning(f"Expected validation sample not found: {output_path}")

            rel_outputs_path = output_dir.relative_to(self._config.output_dir)
            logger.info(f"\U0001f3a5 Validation samples for step {self._global_step} saved in {rel_outputs_path}")

        return video_paths


    @staticmethod
    def _log_training_stats(stats: TrainingStats) -> None:
        """Log training statistics."""
        stats_str = (
            "📊 Training Statistics:\n"
            f" - Total time: {stats.total_time_seconds / 60:.1f} minutes\n"
            f" - Training speed: {stats.steps_per_second:.2f} steps/second\n"
            f" - Samples/second: {stats.samples_per_second:.2f}\n"
            f" - Peak GPU memory: {stats.peak_gpu_memory_gb:.2f} GB"
        )
        if stats.num_processes > 1:
            stats_str += f"\n - Number of processes: {stats.num_processes}\n"
            stats_str += f" - Global batch size: {stats.global_batch_size}"
        logger.info(stats_str)

    def _save_checkpoint(self) -> Path | None:
        """Save the model weights."""
        is_lora = self._config.model.training_mode == "lora"
        is_fsdp = self._accelerator.distributed_type == DistributedType.FSDP

        # Prepare paths
        save_dir = Path(self._config.output_dir) / "checkpoints"
        prefix = "lora" if is_lora else "model"
        filename = f"{prefix}_weights_step_{self._global_step:05d}.safetensors"
        saved_weights_path = save_dir / filename

        # Get state dict (collective operation - all processes must participate)
        self._accelerator.wait_for_everyone()
        full_state_dict = self._accelerator.get_state_dict(self._transformer)

        if not IS_MAIN_PROCESS:
            return None

        save_dir.mkdir(exist_ok=True, parents=True)

        # Determine save precision
        save_dtype = torch.bfloat16 if self._config.checkpoints.precision == "bfloat16" else torch.float32

        # For LoRA: extract only adapter weights; for full: use as-is
        if is_lora:
            unwrapped = self._accelerator.unwrap_model(self._transformer, keep_torch_compile=False)
            # For FSDP, pass full_state_dict since model params aren't directly accessible
            state_dict = get_peft_model_state_dict(unwrapped, state_dict=full_state_dict if is_fsdp else None)

            # Remove "base_model.model." prefix added by PEFT
            state_dict = {k.replace("base_model.model.", "", 1): v for k, v in state_dict.items()}
            state_dict = {
                k.replace("audio_speaker_conditioner.modules_to_save.default.", "audio_speaker_conditioner.", 1): v
                for k, v in state_dict.items()
            }
            state_dict = {
                k.replace(
                    "audio_av_speaker_conditioner.modules_to_save.default.",
                    "audio_av_speaker_conditioner.",
                    1,
                ): v
                for k, v in state_dict.items()
            }
            state_dict = {
                k.replace(
                    "video_av_speaker_projector.modules_to_save.default.",
                    "video_av_speaker_projector.",
                    1,
                ): v
                for k, v in state_dict.items()
            }
            state_dict = {
                k.replace("audio_ref_conditioner.modules_to_save.default.", "audio_ref_conditioner.", 1): v
                for k, v in state_dict.items()
            }
            state_dict = {
                k.replace(
                    "audio_ref_prepend_conditioner.modules_to_save.default.",
                    "audio_ref_prepend_conditioner.",
                    1,
                ): v
                for k, v in state_dict.items()
            }

            # Convert to ComfyUI-compatible format (add "diffusion_model." prefix)
            state_dict = {f"diffusion_model.{k}": v for k, v in state_dict.items()}

            # Cast to configured precision
            state_dict = {k: v.to(save_dtype) if isinstance(v, Tensor) else v for k, v in state_dict.items()}

            # Build metadata for safetensors file
            metadata = self._build_checkpoint_metadata()

            # Save to disk with metadata
            save_file(state_dict, saved_weights_path, metadata=metadata)
        else:
            # Cast to configured precision
            full_state_dict = {k: v.to(save_dtype) if isinstance(v, Tensor) else v for k, v in full_state_dict.items()}

            # Save to disk
            self._accelerator.save(full_state_dict, saved_weights_path)

        rel_path = saved_weights_path.relative_to(self._config.output_dir)
        logger.info(f"💾 {prefix.capitalize()} weights for step {self._global_step} saved in {rel_path}")

        # Keep track of checkpoint paths, and cleanup old checkpoints if needed
        self._checkpoint_paths.append(saved_weights_path)
        self._cleanup_checkpoints()
        return saved_weights_path

    def _cleanup_checkpoints(self) -> None:
        """Clean up old checkpoints."""
        if 0 < self._config.checkpoints.keep_last_n < len(self._checkpoint_paths):
            checkpoints_to_remove = self._checkpoint_paths[: -self._config.checkpoints.keep_last_n]
            for old_checkpoint in checkpoints_to_remove:
                if old_checkpoint.exists():
                    old_checkpoint.unlink()
                    logger.info(f"Removed old checkpoints: {old_checkpoint}")
            # Update the list to only contain kept checkpoints
            self._checkpoint_paths = self._checkpoint_paths[-self._config.checkpoints.keep_last_n :]

    def _build_checkpoint_metadata(self) -> dict[str, str]:
        """Build metadata dictionary for safetensors checkpoint.
        Delegates to the training strategy to get strategy-specific metadata
        that downstream inference pipelines may need.
        Returns:
            Dictionary of string key-value pairs for safetensors metadata.
            Values are converted to strings for safetensors compatibility.
        """
        raw_metadata = self._training_strategy.get_checkpoint_metadata()
        # Convert all values to strings for safetensors compatibility
        metadata = {k: str(v) for k, v in raw_metadata.items()}
        if metadata:
            logger.info(f"Saving checkpoint metadata: {metadata}")
        return metadata

    def _save_config(self) -> None:
        """Save the training configuration as a YAML file in the output directory."""
        if not IS_MAIN_PROCESS:
            return

        config_path = Path(self._config.output_dir) / "training_config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(self._config.model_dump(), f, default_flow_style=False, indent=2)

        logger.info(f"💾 Training configuration saved to: {config_path.relative_to(self._config.output_dir)}")


    def _init_wandb(self) -> None:
        """Initialize Weights & Biases run."""
        if not self._config.wandb.enabled or not IS_MAIN_PROCESS:
            self._wandb_run = None
            return

        wandb_config = self._config.wandb
        run = wandb.init(
            project=wandb_config.project,
            entity=wandb_config.entity,
            name=Path(self._config.output_dir).name,
            tags=wandb_config.tags,
            config=self._config.model_dump(),
        )
        self._wandb_run = run

    def _log_metrics(self, metrics: dict[str, float]) -> None:
        """Log metrics to Weights & Biases."""
        if self._wandb_run is not None:
            self._wandb_run.log(metrics)

    def _log_validation_samples(self, sample_paths: list[Path], prompts: list[str]) -> None:
        """Log validation samples (videos or images) to Weights & Biases."""
        if not self._config.wandb.log_validation_videos or self._wandb_run is None:
            return

        # Determine if outputs are images or videos based on file extension
        is_image = sample_paths and sample_paths[0].suffix.lower() in (".png", ".jpg", ".jpeg", ".heic", ".webp")
        media_cls = wandb.Image if is_image else wandb.Video

        samples = [media_cls(str(path), caption=prompt) for path, prompt in zip(sample_paths, prompts, strict=True)]
        self._wandb_run.log({"validation_samples": samples}, step=self._global_step)
