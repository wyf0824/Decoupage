# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
import pytest
import torch

from ltx_core.model.transformer.model import VisibleSpeechA2VConditioner


def test_zero_init_preserves_query() -> None:
    torch.manual_seed(7)
    conditioner = VisibleSpeechA2VConditioner(video_dim=16, init_scale=0.0)
    query = torch.randn(2, 4, 16)
    state = torch.tensor([[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0]])

    assert torch.equal(conditioner.modulate_query(query, state), query)


def test_state_zero_and_one_learn_distinct_query_modulations() -> None:
    torch.manual_seed(11)
    conditioner = VisibleSpeechA2VConditioner(video_dim=12, init_scale=0.0)
    token = torch.randn(1, 1, 12)
    query = token.expand(1, 4, -1).clone()
    state = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
    target = query + torch.where(state.unsqueeze(-1) == 0, 0.25, -0.25)
    optimizer = torch.optim.SGD(conditioner.parameters(), lr=0.5)

    output = conditioner.modulate_query(query, state)
    loss = torch.nn.functional.mse_loss(output, target)
    loss.backward()
    assert conditioner.state_channel.weight.grad is not None
    assert conditioner.state_channel.weight.grad.abs().sum() > 0
    optimizer.step()

    learned = conditioner.modulate_query(query, state)
    assert not torch.allclose(learned[:, 0], learned[:, 1])


def test_state_values_must_lie_in_unit_interval() -> None:
    conditioner = VisibleSpeechA2VConditioner(video_dim=8)
    query = torch.randn(1, 2, 8)
    with pytest.raises(ValueError, match=r"values must lie in \[0, 1\]"):
        conditioner.modulate_query(query, torch.tensor([[0.0, 2.0]]))
