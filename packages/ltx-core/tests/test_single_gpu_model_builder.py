# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
from types import SimpleNamespace

import torch

from ltx_core.loader.primitives import StateDict
from ltx_core.loader.single_gpu_model_builder import SingleGPUModelBuilder


class _FakeModel:
    def __init__(self) -> None:
        self.audio_speaker_conditioner = SimpleNamespace(
            embedding=torch.nn.Embedding(9, 3)
        )
        self.audio_av_speaker_conditioner = SimpleNamespace(
            embedding=torch.nn.Embedding(9, 3)
        )
        self.visible_speech_a2v_conditioner = None

    def enable_audio_speaker_conditioning(self, max_speakers: int) -> None:
        self.audio_speaker_conditioner = SimpleNamespace(
            embedding=torch.nn.Embedding(max_speakers + 1, 3)
        )

    def enable_audio_av_speaker_conditioning(self, max_speakers: int) -> None:
        self.audio_av_speaker_conditioner = SimpleNamespace(
            embedding=torch.nn.Embedding(max_speakers + 1, 3)
        )

    def enable_visible_speech_a2v_conditioning(self) -> None:
        self.visible_speech_a2v_conditioner = SimpleNamespace(
            state_channel=torch.nn.Linear(1, 7, bias=False)
        )



def test_direct_speaker_weights_resize_optional_embedding_tables() -> None:
    builder = SingleGPUModelBuilder(model_class_configurator=None, model_path="unused")
    model = _FakeModel()
    state_dict = StateDict(
        sd={
            "audio_av_speaker_conditioner.embedding.weight": torch.zeros(5, 3),
        },
        device=torch.device("cpu"),
        size=60,
        dtype={torch.float32},
    )

    builder._ensure_optional_speaker_shapes(model, state_dict)

    assert model.audio_speaker_conditioner.embedding.num_embeddings == 9
    assert model.audio_av_speaker_conditioner.embedding.num_embeddings == 5


def test_direct_visible_speech_weights_enable_state_query_conditioner() -> None:
    builder = SingleGPUModelBuilder(model_class_configurator=None, model_path="unused")
    model = _FakeModel()
    state_dict = StateDict(
        sd={
            "visible_speech_a2v_conditioner.state_channel.weight": torch.zeros(7, 1),
        },
        device=torch.device("cpu"),
        size=56,
        dtype={torch.float32},
    )

    builder._ensure_visible_speech_a2v_conditioner_shape(model, state_dict)

    assert model.visible_speech_a2v_conditioner is not None
    assert model.visible_speech_a2v_conditioner.state_channel.weight.shape == (7, 1)
