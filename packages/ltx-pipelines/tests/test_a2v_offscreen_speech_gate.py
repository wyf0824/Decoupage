# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
import torch

from ltx_pipelines.tiv_multi_csv_v4_audio_dual_audio_latent_null import (
    _build_prompt_offscreen_speech_gate,
    _limit_offscreen_speech_gate_temporal_dose,
    _mix_three_state_modality_predictions,
)


def _video_positions(
    starts: list[float], duration: float = 0.5, spatial_tokens: int = 1
) -> torch.Tensor:
    starts_tensor = torch.tensor(starts).repeat_interleave(spatial_tokens)
    positions = torch.zeros(1, 3, len(starts_tensor), 2)
    positions[:, 0, :, 0] = starts_tensor
    positions[:, 0, :, 1] = starts_tensor + duration
    return positions


def test_offscreen_speech_gate_excludes_silence_and_visible_speech() -> None:
    prompt = """[VISUAL][global caption] Two people talk.
[per shot caption]
[shot 1] [character1] faces the camera.
[shot 2] [character2] listens alone.
[shot 3] An empty room.
[SPEECH]
[0.0-1.0][character1] visible speech
[1.0-2.0][character1] off-screen speech
[2.0-3.0] <NO SPEECH>
"""
    starts = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    positions = torch.zeros(1, 3, 6, 2)
    positions[:, 0, :, 0] = starts
    positions[:, 0, :, 1] = starts + 0.5

    gate = _build_prompt_offscreen_speech_gate(
        prompt=prompt,
        shot_cut_frames=[16, 32],
        video_positions=positions,
        num_latent_frames=6,
        height=1,
        width=1,
        max_speakers=4,
    )

    assert gate.shape == (1, 6)
    assert gate.tolist() == [[0.0, 0.0, 1.0, 1.0, 0.0, 0.0]]


def test_offscreen_speech_gate_routes_identityless_bg_but_not_silence() -> None:
    prompt = """[VISUAL][global caption] A listener remains on screen.
[per shot caption]
[shot 1] [character1] listens without speaking.
[SPEECH]
[0.0-1.0][bg] off-screen narration
[1.0-2.0] <NO SPEECH>
[2.0-3.0][character1] visible speech
"""
    starts = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    positions = torch.zeros(1, 3, 6, 2)
    positions[:, 0, :, 0] = starts
    positions[:, 0, :, 1] = starts + 0.5

    gate = _build_prompt_offscreen_speech_gate(
        prompt=prompt,
        shot_cut_frames=[],
        video_positions=positions,
        num_latent_frames=6,
        height=1,
        width=1,
        max_speakers=4,
    )

    assert gate.shape == (1, 6)
    assert gate.tolist() == [[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]]


def test_three_state_modality_predictions_route_visible_offscreen_and_silence() -> None:
    visible_prediction = torch.tensor([[[20.0], [20.0], [20.0]]])
    native_prediction = torch.tensor([[[10.0], [10.0], [10.0]]])
    null_prediction = torch.tensor([[[0.0], [0.0], [0.0]]])
    visible_state = torch.tensor([[1.0, 0.0, 0.0]])
    offscreen_gate = torch.tensor([[0.0, 1.0, 0.0]])

    mixed = _mix_three_state_modality_predictions(
        visible_prediction,
        native_prediction,
        null_prediction,
        visible_state,
        offscreen_gate,
    )

    assert mixed.tolist() == [[[20.0], [0.0], [10.0]]]


def test_temporal_dose_guard_removes_route_near_span_boundaries() -> None:
    positions = _video_positions([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    raw_gate = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]])

    limited, stats = _limit_offscreen_speech_gate_temporal_dose(
        raw_gate,
        positions,
        transition_guard_seconds=0.5,
    )

    assert limited.tolist() == [[0.0, 1.0, 1.0, 0.0, 0.0, 0.0]]
    assert stats["raw_route_seconds"] == 2.0
    assert stats["limited_route_seconds"] == 1.0
    assert stats["active_span_count"] == 1


def test_temporal_dose_cap_is_shared_across_spans_and_spatial_tokens() -> None:
    positions = _video_positions(
        [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        spatial_tokens=2,
    )
    raw_temporal_gate = torch.tensor(
        [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    )
    raw_gate = raw_temporal_gate.repeat_interleave(2).unsqueeze(0)

    limited, stats = _limit_offscreen_speech_gate_temporal_dose(
        raw_gate,
        positions,
        max_route_seconds=1.5,
    )

    expected_temporal = torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0])
    expected = expected_temporal.repeat_interleave(2).unsqueeze(0)
    torch.testing.assert_close(limited, expected)
    assert stats["raw_route_seconds"] == 3.0
    assert stats["limited_route_seconds"] == 1.5
    assert stats["active_span_count"] == 2
