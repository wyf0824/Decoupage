# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
import torch

from ltx_core.loader.fuse_loras import _prepare_direct_only_weights
from ltx_core.loader.primitives import LoraStateDictWithStrength, StateDict


def _state_dict(sd: dict[str, torch.Tensor]) -> StateDict:
    return StateDict(
        sd=sd,
        device=torch.device("cpu"),
        size=sum(tensor.nbytes for tensor in sd.values()),
        dtype={tensor.dtype for tensor in sd.values()},
    )


def test_direct_only_weights_include_visible_speaker_modules() -> None:
    lora_state = _state_dict(
        {
            "audio_av_speaker_conditioner.embedding.weight": torch.full((2, 3), 2.0),
            "video_av_speaker_projector.weight": torch.full((3, 2), 4.0),
            "visible_speech_a2v_conditioner.state_memory.weight": torch.full((2, 5), 6.0),
            "unrelated.weight": torch.ones(1),
        }
    )

    direct = _prepare_direct_only_weights(
        [LoraStateDictWithStrength(lora_state, 0.5)],
        destination_sd={},
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    assert set(direct) == {
        "audio_av_speaker_conditioner.embedding.weight",
        "video_av_speaker_projector.weight",
        "visible_speech_a2v_conditioner.state_memory.weight",
    }
    assert torch.all(direct["audio_av_speaker_conditioner.embedding.weight"] == 1.0)
    assert torch.all(direct["video_av_speaker_projector.weight"] == 2.0)
    assert torch.all(direct["visible_speech_a2v_conditioner.state_memory.weight"] == 3.0)
