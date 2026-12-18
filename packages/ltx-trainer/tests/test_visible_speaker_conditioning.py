# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
import json

import pytest
import torch

from ltx_trainer.visible_speaker_conditioning import (
    apply_visible_role_intervention,
    build_active_visible_speaker_conditioning,
    build_visible_role_mask,
    load_visible_role_index,
    resolve_visible_roles,
    visible_role_records_from_prompt,
    visible_speech_state_from_ids,
)


def _video_positions() -> torch.Tensor:
    starts = torch.tensor([0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.5, 1.5])
    ends = starts + 0.5
    positions = torch.zeros(1, 3, 8, 2)
    positions[0, 0, :, 0] = starts
    positions[0, 0, :, 1] = ends
    return positions


def test_visible_role_sidecar_loads_flat_and_nested_records(tmp_path) -> None:
    sidecar = tmp_path / "visible.json"
    sidecar.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "global_index": 0,
                        "media_path": "/dataset/nested/sample_a.mp4",
                        "status": "ok",
                        "shots": [
                            {
                                "shot_id": 1,
                                "start": 0.0,
                                "end": 1.0,
                                "visible_characters": ["character1"],
                            },
                            {
                                "shot_id": "shot 2",
                                "start": 1.0,
                                "end": 2.0,
                                "visible_character": "character2",
                            },
                        ],
                    },
                    {
                        "sample_id": "sample_b",
                        "shot_id": 1,
                        "visible_roles": [1, "character2"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    index = load_visible_role_index(sidecar, max_speakers=2)

    assert resolve_visible_roles(index, "nested/sample_a.pt") == {
        1: frozenset({1}),
        2: frozenset({2}),
    }
    assert resolve_visible_roles(index, "sample_b.pt") == {1: frozenset({1, 2})}


def test_active_visible_speaker_intersection_and_offscreen_gate() -> None:
    ids, gate = build_active_visible_speaker_conditioning(
        batch_audio_segments=[
            [
                {
                    "kind": "speech",
                    "start": 0.0,
                    "end": 1.0,
                    "speaker_or_source": "character1",
                },
                {
                    "kind": "speech",
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_or_source": "character2",
                },
            ]
        ],
        batch_visible_roles=[
            [
                {"shot_id": 1, "visible_roles": [1]},
                {"shot_id": 2, "visible_roles": [1]},
            ]
        ],
        batch_shot_ids=[[1, 2]],
        batch_shot_cut_frames=[[16]],
        video_positions=_video_positions(),
        num_latent_frames=4,
        height=1,
        width=2,
        max_speakers=2,
    )

    assert ids.tolist() == [[1, 1, 1, 1, 0, 0, 0, 0]]
    assert gate.tolist() == [[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]]


def test_audio_intervals_project_by_half_token_overlap_and_ignore_zero_length() -> None:
    ids, _ = build_active_visible_speaker_conditioning(
        batch_audio_segments=[
            [
                {
                    "kind": "speech",
                    "start": 0.0,
                    "end": 0.2,
                    "speaker_or_source": "character1",
                },
                {
                    "kind": "speech",
                    "start": 0.5,
                    "end": 0.8,
                    "speaker_or_source": "character1",
                },
                {
                    "kind": "speech",
                    "start": 1.0,
                    "end": 1.0,
                    "speaker_or_source": "character1",
                },
            ]
        ],
        batch_visible_roles=[[{"shot_id": 1, "visible_roles": [1, 5]}]],
        batch_shot_ids=[[1]],
        batch_shot_cut_frames=[[]],
        video_positions=_video_positions(),
        num_latent_frames=4,
        height=1,
        width=2,
        max_speakers=4,
    )

    assert ids.tolist() == [[0, 0, 1, 1, 0, 0, 0, 0]]


def test_visible_role_mask_preserves_multiple_characters_per_shot() -> None:
    mask = build_visible_role_mask(
        batch_visible_roles=[
            [
                {"shot_id": 1, "visible_roles": [1, 3]},
                {"shot_id": 2, "visible_roles": [2, 4]},
            ]
        ],
        batch_shot_ids=[[1, 2]],
        batch_shot_cut_frames=[[16]],
        num_latent_frames=4,
        height=1,
        width=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        max_speakers=4,
    )

    assert mask.tolist() == [
        [
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
        ]
    ]


def test_prompt_visible_roles_ignore_speaker_state_suffix() -> None:
    prompt = """[global caption] Test scene.
[per shot caption]
[shot 1] Close-up of [character1]. Speaker state: [character2] speaks off-screen.
[shot 2] Two-shot of [character2] and [character4]. Speaker state: silence.
[SPEECH]
[0.0-1.0][character2] hello
"""

    assert visible_role_records_from_prompt(prompt, max_speakers=4) == [
        {"shot_id": 1, "visible_roles": [1]},
        {"shot_id": 2, "visible_roles": [2, 4]},
    ]


def test_visible_role_interventions_preserve_shape_and_swap_channels() -> None:
    mask = torch.tensor([[[1.0, 0.0, 1.0, 0.0]]])

    assert torch.equal(apply_visible_role_intervention(mask, "normal"), mask)
    assert torch.equal(
        apply_visible_role_intervention(mask, "zero"),
        torch.zeros_like(mask),
    )
    assert apply_visible_role_intervention(mask, "cyclic_swap").tolist() == [
        [[0.0, 1.0, 0.0, 1.0]]
    ]

    with pytest.raises(ValueError, match="Unknown video visible-role intervention"):
        apply_visible_role_intervention(mask, "bad")


def test_silence_keeps_generic_a2v_path_open() -> None:
    ids, gate = build_active_visible_speaker_conditioning(
        batch_audio_segments=[[]],
        batch_visible_roles=[
            [
                {"shot_id": 1, "visible_roles": [1]},
                {"shot_id": 2, "visible_roles": [2]},
            ]
        ],
        batch_shot_ids=[[1, 2]],
        batch_shot_cut_frames=[[16]],
        video_positions=_video_positions(),
        num_latent_frames=4,
        height=1,
        width=2,
        max_speakers=2,
    )

    assert torch.equal(ids, torch.zeros_like(ids))
    assert torch.equal(gate, torch.ones_like(gate))


def test_missing_shot_visibility_fails_closed() -> None:
    with pytest.raises(ValueError, match=r"Missing visible-role labels for shot ids \[2\]"):
        build_active_visible_speaker_conditioning(
            batch_audio_segments=[[]],
            batch_visible_roles=[[{"shot_id": 1, "visible_roles": [1]}]],
            batch_shot_ids=[[1, 2]],
            batch_shot_cut_frames=[[16]],
            video_positions=_video_positions(),
            num_latent_frames=4,
            height=1,
            width=2,
            max_speakers=2,
        )


def test_visible_speech_state_treats_silence_and_offscreen_as_active_zero() -> None:
    ids = torch.tensor([[0, 1, 0, 2]])
    state = visible_speech_state_from_ids(ids, dtype=torch.float32)

    assert state.tolist() == [[0.0, 1.0, 0.0, 1.0]]
    assert state.dtype == torch.float32
