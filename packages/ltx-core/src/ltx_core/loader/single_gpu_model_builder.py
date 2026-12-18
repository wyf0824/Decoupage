# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
import logging
from dataclasses import dataclass, field, replace
from typing import Generic

import torch

from ltx_core.loader.fuse_loras import apply_loras
from ltx_core.loader.module_ops import ModuleOps
from ltx_core.loader.primitives import (
    LoRAAdaptableProtocol,
    LoraPathStrengthAndSDOps,
    LoraStateDictWithStrength,
    ModelBuilderProtocol,
    StateDict,
    StateDictLoader,
)
from ltx_core.loader.registry import DummyRegistry, Registry
from ltx_core.loader.sd_ops import SDOps
from ltx_core.loader.sft_loader import SafetensorsModelStateDictLoader
from ltx_core.model.model_protocol import ModelConfigurator, ModelType

logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SingleGPUModelBuilder(Generic[ModelType], ModelBuilderProtocol[ModelType], LoRAAdaptableProtocol):
    """
    Builder for PyTorch models residing on a single GPU.
    Attributes:
        model_class_configurator: Class responsible for constructing the model from a config dict.
        model_path: Path (or tuple of shard paths) to the model's `.safetensors` checkpoint(s).
        model_sd_ops: Optional state-dict operations applied when loading the model weights.
        module_ops: Sequence of module-level mutations applied to the meta model before weight loading.
        loras: Sequence of LoRA adapters (path, strength, optional sd_ops) to fuse into the model.
        model_loader: Strategy for loading state dicts from disk. Defaults to
            :class:`SafetensorsModelStateDictLoader`.
        registry: Cache for already-loaded state dicts. Defaults to :class:`DummyRegistry` (no caching).
        lora_load_device: Device used when loading LoRA weight tensors from disk. Defaults to
            ``torch.device("cpu")``, which keeps LoRA weights in CPU memory and transfers them to
            the target GPU sequentially during fusion, reducing peak GPU memory usage compared to
            loading all LoRA weights directly onto the GPU at once.
    """

    model_class_configurator: type[ModelConfigurator[ModelType]]
    model_path: str | tuple[str, ...]
    model_sd_ops: SDOps | None = None
    module_ops: tuple[ModuleOps, ...] = field(default_factory=tuple)
    loras: tuple[LoraPathStrengthAndSDOps, ...] = field(default_factory=tuple)
    model_loader: StateDictLoader = field(default_factory=SafetensorsModelStateDictLoader)
    registry: Registry = field(default_factory=DummyRegistry)
    lora_load_device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    audio_ref_prepend_ref_dim: int | None = None

    def lora(self, lora_path: str, strength: float = 1.0, sd_ops: SDOps | None = None) -> "SingleGPUModelBuilder":
        return replace(self, loras=(*self.loras, LoraPathStrengthAndSDOps(lora_path, strength, sd_ops)))

    def model_config(self) -> dict:
        first_shard_path = self.model_path[0] if isinstance(self.model_path, tuple) else self.model_path
        return self.model_loader.metadata(first_shard_path)

    def meta_model(self, config: dict, module_ops: tuple[ModuleOps, ...]) -> ModelType:
        with torch.device("meta"):
            model = self.model_class_configurator.from_config(config)
        for module_op in module_ops:
            if module_op.matcher(model):
                model = module_op.mutator(model)
        return model

    def load_sd(
        self, paths: list[str], registry: Registry, device: torch.device | None, sd_ops: SDOps | None = None
    ) -> StateDict:
        state_dict = registry.get(paths, sd_ops)
        if state_dict is None:
            state_dict = self.model_loader.load(paths, sd_ops=sd_ops, device=device)
            registry.add(paths, sd_ops=sd_ops, state_dict=state_dict)
        return state_dict

    def _return_model(self, meta_model: ModelType, device: torch.device) -> ModelType:
        uninitialized_params = [name for name, param in meta_model.named_parameters() if str(param.device) == "meta"]
        uninitialized_buffers = [name for name, buffer in meta_model.named_buffers() if str(buffer.device) == "meta"]
        uninitialized_params, uninitialized_buffers = self._materialize_optional_audio_conditioners(
            meta_model,
            uninitialized_params,
            uninitialized_buffers,
            device,
        )
        if uninitialized_params or uninitialized_buffers:
            logger.warning(f"Uninitialized parameters or buffers: {uninitialized_params + uninitialized_buffers}")
            return meta_model
        retval = meta_model.to(device)
        return retval

    def _materialize_optional_audio_conditioners(
        self,
        meta_model: ModelType,
        uninitialized_params: list[str],
        uninitialized_buffers: list[str],
        device: torch.device,
    ) -> tuple[list[str], list[str]]:
        """Initialize newly added optional audio conditioner weights absent from older checkpoints."""
        optional_param_names = {
            "audio_speaker_conditioner.embedding.weight",
            "audio_speaker_conditioner.proj.weight",
            "audio_speaker_conditioner.proj.bias",
            "audio_av_speaker_conditioner.embedding.weight",
            "audio_av_speaker_conditioner.proj.weight",
            "audio_av_speaker_conditioner.proj.bias",
            "video_av_speaker_projector.weight",
            "video_av_speaker_projector.bias",
            "audio_ref_conditioner.gate",
            "audio_ref_conditioner.net.0.weight",
            "audio_ref_conditioner.net.0.bias",
            "audio_ref_conditioner.net.1.weight",
            "audio_ref_conditioner.net.1.bias",
            "audio_ref_conditioner.net.3.weight",
            "audio_ref_conditioner.net.3.bias",
            "audio_ref_conditioner.adaln_net.0.weight",
            "audio_ref_conditioner.adaln_net.0.bias",
            "audio_ref_conditioner.adaln_net.1.weight",
            "audio_ref_conditioner.adaln_net.1.bias",
            "audio_ref_conditioner.adaln_net.3.weight",
            "audio_ref_conditioner.adaln_net.3.bias",
            "audio_ref_conditioner.sink_token",
            "audio_ref_conditioner.role_embedding.weight",
            "audio_ref_conditioner.token_memory.q_norm.weight",
            "audio_ref_conditioner.token_memory.k_norm.weight",
            "audio_ref_conditioner.token_memory.to_q.weight",
            "audio_ref_conditioner.token_memory.to_q.bias",
            "audio_ref_conditioner.token_memory.to_k.weight",
            "audio_ref_conditioner.token_memory.to_k.bias",
            "audio_ref_conditioner.token_memory.to_v.weight",
            "audio_ref_conditioner.token_memory.to_v.bias",
            "audio_ref_conditioner.token_memory.to_out.0.weight",
            "audio_ref_conditioner.token_memory.to_out.0.bias",
            "audio_ref_conditioner.block_memory.q_norm.weight",
            "audio_ref_conditioner.block_memory.k_norm.weight",
            "audio_ref_conditioner.block_memory.to_q.weight",
            "audio_ref_conditioner.block_memory.to_q.bias",
            "audio_ref_conditioner.block_memory.to_k.weight",
            "audio_ref_conditioner.block_memory.to_k.bias",
            "audio_ref_conditioner.block_memory.to_v.weight",
            "audio_ref_conditioner.block_memory.to_v.bias",
            "audio_ref_conditioner.block_memory.to_out.0.weight",
            "audio_ref_conditioner.block_memory.to_out.0.bias",
            "audio_ref_prepend_conditioner.net.0.weight",
            "audio_ref_prepend_conditioner.net.0.bias",
            "audio_ref_prepend_conditioner.net.1.weight",
            "audio_ref_prepend_conditioner.net.1.bias",
            "audio_ref_prepend_conditioner.net.3.weight",
            "audio_ref_prepend_conditioner.net.3.bias",
        }

        if not uninitialized_params:
            return uninitialized_params, uninitialized_buffers
        if set(uninitialized_params) - optional_param_names:
            return uninitialized_params, uninitialized_buffers
        if uninitialized_buffers:
            return uninitialized_params, uninitialized_buffers

        missing_conditioners = []
        missing_speaker = any(name.startswith("audio_speaker_conditioner.") for name in uninitialized_params)
        missing_av_speaker = any(
            name.startswith("audio_av_speaker_conditioner.") for name in uninitialized_params
        )
        missing_video_av_speaker = any(
            name.startswith("video_av_speaker_projector.") for name in uninitialized_params
        )
        missing_ref = any(name.startswith("audio_ref_conditioner.") for name in uninitialized_params)
        missing_ref_prepend = any(name.startswith("audio_ref_prepend_conditioner.") for name in uninitialized_params)

        speaker_conditioner = getattr(meta_model, "audio_speaker_conditioner", None)
        if speaker_conditioner is not None and missing_speaker:
            missing_conditioners.append("audio_speaker_conditioner")
            speaker_conditioner.to_empty(device=device)
            torch.nn.init.normal_(speaker_conditioner.embedding.weight, mean=0.0, std=0.02)
            torch.nn.init.zeros_(speaker_conditioner.proj.weight)
            torch.nn.init.zeros_(speaker_conditioner.proj.bias)

        av_speaker_conditioner = getattr(meta_model, "audio_av_speaker_conditioner", None)
        if av_speaker_conditioner is not None and missing_av_speaker:
            missing_conditioners.append("audio_av_speaker_conditioner")
            av_speaker_conditioner.to_empty(device=device)
            torch.nn.init.normal_(av_speaker_conditioner.embedding.weight, mean=0.0, std=0.02)
            torch.nn.init.zeros_(av_speaker_conditioner.proj.weight)
            torch.nn.init.zeros_(av_speaker_conditioner.proj.bias)

        video_av_speaker_projector = getattr(meta_model, "video_av_speaker_projector", None)
        if video_av_speaker_projector is not None and missing_video_av_speaker:
            missing_conditioners.append("video_av_speaker_projector")
            video_av_speaker_projector.to_empty(device=device)
            torch.nn.init.zeros_(video_av_speaker_projector.weight)
            torch.nn.init.zeros_(video_av_speaker_projector.bias)

        ref_conditioner = getattr(meta_model, "audio_ref_conditioner", None)
        if ref_conditioner is not None and missing_ref:
            missing_conditioners.append("audio_ref_conditioner")
            ref_conditioner.to_empty(device=device)
            torch.nn.init.ones_(ref_conditioner.gate)
            torch.nn.init.ones_(ref_conditioner.net[0].weight)
            torch.nn.init.zeros_(ref_conditioner.net[0].bias)
            torch.nn.init.kaiming_uniform_(ref_conditioner.net[1].weight, a=5**0.5)
            torch.nn.init.zeros_(ref_conditioner.net[1].bias)
            torch.nn.init.zeros_(ref_conditioner.net[3].weight)
            torch.nn.init.zeros_(ref_conditioner.net[3].bias)
            torch.nn.init.ones_(ref_conditioner.adaln_net[0].weight)
            torch.nn.init.zeros_(ref_conditioner.adaln_net[0].bias)
            torch.nn.init.kaiming_uniform_(ref_conditioner.adaln_net[1].weight, a=5**0.5)
            torch.nn.init.zeros_(ref_conditioner.adaln_net[1].bias)
            torch.nn.init.zeros_(ref_conditioner.adaln_net[3].weight)
            torch.nn.init.zeros_(ref_conditioner.adaln_net[3].bias)
            torch.nn.init.zeros_(ref_conditioner.sink_token)
            torch.nn.init.normal_(ref_conditioner.role_embedding.weight, mean=0.0, std=0.02)
            torch.nn.init.ones_(ref_conditioner.token_memory.q_norm.weight)
            torch.nn.init.ones_(ref_conditioner.token_memory.k_norm.weight)
            torch.nn.init.kaiming_uniform_(ref_conditioner.token_memory.to_q.weight, a=5**0.5)
            torch.nn.init.zeros_(ref_conditioner.token_memory.to_q.bias)
            torch.nn.init.kaiming_uniform_(ref_conditioner.token_memory.to_k.weight, a=5**0.5)
            torch.nn.init.zeros_(ref_conditioner.token_memory.to_k.bias)
            torch.nn.init.kaiming_uniform_(ref_conditioner.token_memory.to_v.weight, a=5**0.5)
            torch.nn.init.zeros_(ref_conditioner.token_memory.to_v.bias)
            torch.nn.init.zeros_(ref_conditioner.token_memory.to_out[0].weight)
            torch.nn.init.zeros_(ref_conditioner.token_memory.to_out[0].bias)
            torch.nn.init.ones_(ref_conditioner.block_memory.q_norm.weight)
            torch.nn.init.ones_(ref_conditioner.block_memory.k_norm.weight)
            torch.nn.init.kaiming_uniform_(ref_conditioner.block_memory.to_q.weight, a=5**0.5)
            torch.nn.init.zeros_(ref_conditioner.block_memory.to_q.bias)
            torch.nn.init.kaiming_uniform_(ref_conditioner.block_memory.to_k.weight, a=5**0.5)
            torch.nn.init.zeros_(ref_conditioner.block_memory.to_k.bias)
            torch.nn.init.kaiming_uniform_(ref_conditioner.block_memory.to_v.weight, a=5**0.5)
            torch.nn.init.zeros_(ref_conditioner.block_memory.to_v.bias)
            torch.nn.init.zeros_(ref_conditioner.block_memory.to_out[0].weight)
            torch.nn.init.zeros_(ref_conditioner.block_memory.to_out[0].bias)

        ref_prepend_conditioner = getattr(meta_model, "audio_ref_prepend_conditioner", None)
        if ref_prepend_conditioner is not None and missing_ref_prepend:
            missing_conditioners.append("audio_ref_prepend_conditioner")
            ref_prepend_conditioner.to_empty(device=device)
            torch.nn.init.ones_(ref_prepend_conditioner.net[0].weight)
            torch.nn.init.zeros_(ref_prepend_conditioner.net[0].bias)
            torch.nn.init.kaiming_uniform_(ref_prepend_conditioner.net[1].weight, a=5**0.5)
            torch.nn.init.zeros_(ref_prepend_conditioner.net[1].bias)
            torch.nn.init.zeros_(ref_prepend_conditioner.net[3].weight)
            torch.nn.init.zeros_(ref_prepend_conditioner.net[3].bias)

        logger.warning(
            "Checkpoint does not contain optional audio conditioner weights for "
            f"{missing_conditioners}; using zero-output initialized values for those modules."
        )
        return [], uninitialized_buffers

    def build(self, device: torch.device | None = None, dtype: torch.dtype | None = None) -> ModelType:
        device = torch.device("cuda") if device is None else device
        config = self.model_config()
        meta_model = self.meta_model(config, self.module_ops)
        model_paths = list(self.model_path) if isinstance(self.model_path, tuple) else [self.model_path]
        model_state_dict = self.load_sd(model_paths, sd_ops=self.model_sd_ops, registry=self.registry, device=device)

        lora_strengths = [lora.strength for lora in self.loras]
        if not lora_strengths or (min(lora_strengths) == 0 and max(lora_strengths) == 0):
            sd = model_state_dict.sd
            if dtype is not None:
                sd = {key: value.to(dtype=dtype) for key, value in model_state_dict.sd.items()}
            meta_model.load_state_dict(sd, strict=False, assign=True)
            return self._return_model(meta_model, device)

        lora_state_dicts = [
            self.load_sd([lora.path], sd_ops=lora.sd_ops, registry=self.registry, device=self.lora_load_device)
            for lora in self.loras
        ]
        lora_sd_and_strengths = [
            LoraStateDictWithStrength(sd, strength)
            for sd, strength in zip(lora_state_dicts, lora_strengths, strict=True)
        ]
        final_sd = apply_loras(
            model_sd=model_state_dict,
            lora_sd_and_strengths=lora_sd_and_strengths,
            dtype=dtype,
            destination_sd=model_state_dict if isinstance(self.registry, DummyRegistry) else None,
        )
        self._ensure_optional_speaker_shapes(meta_model, final_sd)
        self._ensure_visible_speech_a2v_conditioner_shape(meta_model, final_sd)
        self._ensure_audio_ref_prepend_shape(meta_model, final_sd)
        meta_model.load_state_dict(final_sd.sd, strict=False, assign=True)
        return self._return_model(meta_model, device)

    def _ensure_optional_speaker_shapes(self, meta_model: ModelType, final_sd: StateDict) -> None:
        """Match optional speaker table sizes to direct weights stored in a LoRA file."""
        conditioners = (
            ("audio_speaker_conditioner", "enable_audio_speaker_conditioning"),
            ("audio_av_speaker_conditioner", "enable_audio_av_speaker_conditioning"),
        )
        for conditioner_name, enable_method_name in conditioners:
            weight = final_sd.sd.get(f"{conditioner_name}.embedding.weight")
            enable_method = getattr(meta_model, enable_method_name, None)
            if weight is None or enable_method is None:
                continue

            requested_max_speakers = int(weight.shape[0]) - 1
            conditioner = getattr(meta_model, conditioner_name, None)
            embedding = getattr(conditioner, "embedding", None)
            current_max_speakers = (
                int(embedding.num_embeddings) - 1 if embedding is not None else None
            )
            if current_max_speakers == requested_max_speakers:
                continue
            enable_method(max_speakers=requested_max_speakers)

    def _ensure_visible_speech_a2v_conditioner_shape(
        self,
        meta_model: ModelType,
        final_sd: StateDict,
    ) -> None:
        """Instantiate the scalar state-query conditioner stored as direct LoRA weights."""
        weight = final_sd.sd.get("visible_speech_a2v_conditioner.state_channel.weight")
        enable_method = getattr(meta_model, "enable_visible_speech_a2v_conditioning", None)
        if weight is None or enable_method is None:
            return
        conditioner = getattr(meta_model, "visible_speech_a2v_conditioner", None)
        state_channel = getattr(conditioner, "state_channel", None)
        if state_channel is not None and tuple(state_channel.weight.shape) == tuple(weight.shape):
            return
        enable_method()

    def _ensure_audio_ref_prepend_shape(self, meta_model: ModelType, final_sd: StateDict) -> None:
        """Match optional ref-audio prepend conditioner shape to direct LoRA weights."""
        weight = final_sd.sd.get("audio_ref_prepend_conditioner.net.1.weight")
        requested_ref_dim = self.audio_ref_prepend_ref_dim
        if requested_ref_dim is None and weight is not None:
            requested_ref_dim = int(weight.shape[1])
        if requested_ref_dim is None or not hasattr(meta_model, "enable_audio_ref_mel_prepend_conditioning"):
            return

        conditioner = getattr(meta_model, "audio_ref_prepend_conditioner", None)
        current_ref_dim = getattr(conditioner, "ref_dim", requested_ref_dim)
        if current_ref_dim == requested_ref_dim:
            return
        meta_model.enable_audio_ref_mel_prepend_conditioning(ref_dim=requested_ref_dim, force=True)
