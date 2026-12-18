# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
import torch

from ltx_pipelines.tiv_multi_csv_v4_audio_sparse_self_cross import (
    _build_prompt_visible_speech_state,
    _visible_speech_query_temperature,
    _visible_speech_residual_gain,
)


def test_prompt_visible_speech_state_marks_only_matched_visible_speech() -> None:
    prompt = """[VISUAL][global caption] Two people talk.
[per shot caption]
[shot 1] [character1] and [character2] face each other. Speaker state: [character1] speaks.
[shot 2] [character1] listens alone. Speaker state: [character2] speaks off-screen.
[SPEECH]
[0.0-1.0][character1] hello
[1.0-2.0][character2] goodbye
"""
    starts = torch.tensor([0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.5, 1.5])
    positions = torch.zeros(3, 3, 8, 2)
    positions[:, 0, :, 0] = starts
    positions[:, 0, :, 1] = starts + 0.5

    state = _build_prompt_visible_speech_state(
        prompt=prompt,
        shot_cut_frames=[16],
        video_positions=positions,
        num_latent_frames=4,
        height=1,
        width=2,
        max_speakers=4,
    )

    assert state.shape == (1, 8)
    assert state.tolist() == [[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]]


def test_prompt_visible_speech_state_marks_silence_quiet() -> None:
    positions = torch.zeros(1, 3, 1, 2)

    state = _build_prompt_visible_speech_state(
        prompt="[VISUAL][global caption] An empty room.\n[shot 1] No characters.",
        shot_cut_frames=[],
        video_positions=positions,
        num_latent_frames=1,
        height=1,
        width=1,
        max_speakers=4,
    )

    assert state.tolist() == [[0.0]]


def test_prompt_visible_speech_state_counterfactual_interventions() -> None:
    prompt = """[VISUAL][global caption] One person.
[per shot caption]
[shot 1] [character1] faces the camera.
[SPEECH]
[0.0-1.0][character1] hello
"""
    positions = torch.zeros(1, 3, 2, 2)
    positions[:, 0, 1, :] = 0.5
    kwargs = dict(
        prompt=prompt,
        shot_cut_frames=[],
        video_positions=positions,
        num_latent_frames=2,
        height=1,
        width=1,
        max_speakers=4,
    )

    all_quiet = _build_prompt_visible_speech_state(**kwargs, intervention="all_quiet")
    all_speech = _build_prompt_visible_speech_state(**kwargs, intervention="all_speech")

    assert torch.equal(all_quiet, torch.zeros_like(all_quiet))
    assert torch.equal(all_speech, torch.ones_like(all_speech))


def test_visible_speech_residual_gain_interpolates_state() -> None:
    state = torch.tensor([[0.0, 1.0, 0.25]])
    gain = _visible_speech_residual_gain(state, state1_gain=1.25, state0_gain=0.75)

    assert torch.allclose(
        gain,
        torch.tensor([[0.75, 1.25, 0.875]]),
    )


def test_visible_speech_query_temperature_interpolates_state() -> None:
    state = torch.tensor([[0.0, 1.0, 0.25]])
    temperature = _visible_speech_query_temperature(
        state,
        state1_temperature=1.0,
        state0_temperature=2.0,
    )
    assert torch.allclose(temperature, torch.tensor([[2.0, 1.0, 1.75]]))
