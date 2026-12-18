# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
import pytest
import torch

from ltx_core.model.transformer.attention import Attention, AttentionFunction


def first_value_attention(q, k, v, heads, mask):
    del k, heads, mask
    return v[:, :1].expand(-1, q.shape[1], -1)


def identity_attention() -> Attention:
    attention = Attention(
        query_dim=4,
        context_dim=4,
        heads=2,
        dim_head=2,
        attention_function=first_value_attention,
        apply_gated_attention=False,
    )
    with torch.no_grad():
        for layer in (attention.to_q, attention.to_k, attention.to_v, attention.to_out[0]):
            layer.weight.copy_(torch.eye(4))
            layer.bias.zero_()
    return attention


def test_temporal_null_uses_projected_value_mean_and_keeps_state1_exact():
    attention = identity_attention()
    x = torch.tensor([[[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]]])
    context = torch.tensor(
        [[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]]
    )
    native = attention(x, context=context)
    mixed = attention(
        x,
        context=context,
        temporal_null_mask=torch.tensor([[False, True]]),
    )

    assert torch.equal(mixed[:, :1], native[:, :1])
    torch.testing.assert_close(mixed[:, 1], context.float().mean(dim=1))


def test_temporal_null_averages_only_allowed_audio_keys_per_query():
    attention = identity_attention()
    x = torch.zeros(1, 2, 4)
    context = torch.tensor(
        [[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]]
    )
    additive_mask = torch.tensor(
        [[[[0.0, 0.0, -10000.0], [-10000.0, 0.0, 0.0]]]]
    )
    out = attention(
        x,
        context=context,
        mask=additive_mask,
        temporal_null_mask=torch.tensor([[True, True]]),
    )

    torch.testing.assert_close(out[:, 0], context[:, :2].float().mean(dim=1))
    torch.testing.assert_close(out[:, 1], context[:, 1:].float().mean(dim=1))


def test_temporal_null_validates_query_shape():
    attention = identity_attention()
    with pytest.raises(ValueError, match="must match query tokens"):
        attention(
            torch.zeros(1, 2, 4),
            context=torch.zeros(1, 3, 4),
            temporal_null_mask=torch.zeros(1, 3, dtype=torch.bool),
        )


def test_temporal_null_rejects_query_with_no_allowed_keys():
    attention = identity_attention()
    with pytest.raises(ValueError, match="no allowed context keys"):
        attention(
            torch.zeros(1, 1, 4),
            context=torch.zeros(1, 2, 4),
            mask=torch.full((1, 1, 1, 2), -10000.0),
            temporal_null_mask=torch.ones(1, 1, dtype=torch.bool),
        )


def test_selective_temporal_zero_keeps_state1_and_unselected_head_exact():
    attention = identity_attention()
    attention.attention_function = AttentionFunction.PYTORCH
    x = torch.tensor([[[1.0, 0.0, 0.5, 1.0], [0.0, 1.0, 1.0, 0.5]]])
    context = torch.tensor(
        [[[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.5, 0.5]]]
    )
    query_bounds = torch.tensor([[[0.0, 0.5], [0.5, 1.0]]])
    context_centers = torch.tensor([[0.25, 0.75, 1.25]])
    native = attention(x, context=context)

    attention.selective_temporal_mode = "zero"
    attention.selective_temporal_heads = (0,)
    controlled = attention(
        x,
        context=context,
        query_time_positions=query_bounds,
        context_time_positions=context_centers,
        selective_temporal_state=torch.tensor([[1.0, 0.0]]),
    )

    assert torch.equal(controlled[:, :1], native[:, :1])
    assert torch.equal(controlled[:, 1:, 2:], native[:, 1:, 2:])
    assert not torch.equal(controlled[:, 1:, :2], native[:, 1:, :2])


def test_selective_temporal_rejects_renormalizing_av_mask():
    attention = identity_attention()
    attention.selective_temporal_mode = "zero"
    attention.selective_temporal_heads = (0,)
    with pytest.raises(ValueError, match="requires full unmasked"):
        attention(
            torch.zeros(1, 1, 4),
            context=torch.zeros(1, 2, 4),
            mask=torch.zeros(1, 1, 1, 2),
            query_time_positions=torch.tensor([[[0.0, 0.5]]]),
            context_time_positions=torch.tensor([[0.25, 0.75]]),
            selective_temporal_state=torch.zeros(1, 1),
        )


def test_semantic_null_kv_routes_each_query_before_shared_output_projection():
    attention = identity_attention()
    x = torch.tensor([[[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]]])
    speech_context = torch.tensor(
        [[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]]
    )
    null_context = torch.tensor(
        [[[-1.0, -2.0, -3.0, -4.0], [-5.0, -6.0, -7.0, -8.0]]]
    )
    null_kv = attention.project_context_kv(null_context)

    speech_out = attention(x, context=speech_context)
    null_out = attention(x, context=null_context)
    routed = attention(
        x,
        context=speech_context,
        null_context_kv=null_kv,
        native_context_weight=torch.tensor([[1.0, 0.0]]),
    )

    assert torch.equal(routed[:, :1], speech_out[:, :1])
    assert torch.equal(routed[:, 1:], null_out[:, 1:])


def test_semantic_null_kv_interpolates_native_and_null_attention():
    attention = identity_attention()
    x = torch.zeros(1, 1, 4)
    speech_context = torch.tensor([[[2.0, 4.0, 6.0, 8.0]]])
    null_context = torch.tensor([[[0.0, 2.0, 4.0, 6.0]]])
    null_kv = attention.project_context_kv(null_context)

    routed = attention(
        x,
        context=speech_context,
        null_context_kv=null_kv,
        native_context_weight=torch.tensor([[0.25]]),
    )
    expected = 0.25 * attention(x, context=speech_context) + 0.75 * attention(
        x, context=null_context
    )
    torch.testing.assert_close(routed, expected)


def test_semantic_null_kv_rejects_out_of_range_route_weight():
    attention = identity_attention()
    with pytest.raises(ValueError, match="must be finite and lie in"):
        attention(
            torch.zeros(1, 1, 4),
            context=torch.zeros(1, 2, 4),
            null_context_kv=attention.project_context_kv(torch.zeros(1, 2, 4)),
            native_context_weight=torch.tensor([[-0.1]]),
        )


def test_model_routes_only_active_offscreen_speech_queries():
    from types import SimpleNamespace

    from ltx_core.guidance.perturbations import BatchedPerturbationConfig
    from ltx_core.model.transformer.model import LTXModel

    class CaptureBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.kwargs = None

        def forward(self, **kwargs):
            self.kwargs = kwargs
            return kwargs["video"], kwargs["audio"]

    model = LTXModel.__new__(LTXModel)
    torch.nn.Module.__init__(model)
    block = CaptureBlock()
    model.transformer_blocks = torch.nn.ModuleList([block])
    model._enable_gradient_checkpointing = False
    model._a2v_null_capture_active = False
    model._a2v_null_route_active = True
    model._a2v_null_route_strength = 1.0
    null_kv = (torch.randn(1, 3, 4), torch.randn(1, 3, 4))
    model._a2v_null_kv_cache = [(null_kv, None)]

    video = SimpleNamespace(
        enabled=True,
        x=torch.zeros(1, 2, 4),
        a2v_null_route_gate=torch.tensor([[0.0, 1.0]]),
    )
    audio = SimpleNamespace(enabled=True, x=torch.zeros(1, 3, 4))
    model._process_transformer_blocks(
        video,
        audio,
        BatchedPerturbationConfig.empty(batch_size=1),
    )

    assert block.kwargs["a2v_null_context_kv"] is null_kv
    assert block.kwargs["a2v_null_mask"] is None
    torch.testing.assert_close(
        block.kwargs["a2v_native_context_weight"],
        torch.tensor([[1.0, 0.0]]),
    )
