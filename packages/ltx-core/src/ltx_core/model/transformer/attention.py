# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
from enum import Enum
from typing import Protocol

import torch

from ltx_core.model.transformer.rope import LTXRopeType, apply_rotary_emb

memory_efficient_attention = None
flash_attn_interface = None
try:
    from xformers.ops import memory_efficient_attention
except ImportError:
    memory_efficient_attention = None
try:
    # FlashAttention3 and XFormersAttention cannot be used together
    if memory_efficient_attention is None:
        import flash_attn_interface
except ImportError:
    flash_attn_interface = None


class AttentionCallable(Protocol):
    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, mask: torch.Tensor | None = None
    ) -> torch.Tensor: ...


class PytorchAttention(AttentionCallable):
    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        b, _, dim_head = q.shape
        dim_head //= heads
        q, k, v = (t.view(b, -1, heads, dim_head).transpose(1, 2) for t in (q, k, v))

        if mask is not None:
            # add a batch dimension if there isn't already one
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            # add a heads dimension if there isn't already one
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)

        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(b, -1, heads * dim_head)
        return out


class XFormersAttention(AttentionCallable):
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        heads: int,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if memory_efficient_attention is None:
            raise RuntimeError("XFormersAttention was selected but `xformers` is not installed.")

        b, _, dim_head = q.shape
        dim_head //= heads

        # xformers expects [B, M, H, K]
        q, k, v = (t.view(b, -1, heads, dim_head) for t in (q, k, v))

        if mask is not None:
            # add a singleton batch dimension
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            # add a singleton heads dimension
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
            # pad to a multiple of 8
            pad = 8 - mask.shape[-1] % 8
            # the xformers docs says that it's allowed to have a mask of shape (1, Nq, Nk)
            # but when using separated heads, the shape has to be (B, H, Nq, Nk)
            # in flux, this matrix ends up being over 1GB
            # here, we create a mask with the same batch/head size as the input mask (potentially singleton or full)
            mask_out = torch.empty(
                [mask.shape[0], mask.shape[1], q.shape[1], mask.shape[-1] + pad], dtype=q.dtype, device=q.device
            )

            mask_out[..., : mask.shape[-1]] = mask
            # doesn't this remove the padding again??
            mask = mask_out[..., : mask.shape[-1]]
            mask = mask.expand(b, heads, -1, -1)

        out = memory_efficient_attention(q.to(v.dtype), k.to(v.dtype), v, attn_bias=mask, p=0.0)
        out = out.reshape(b, -1, heads * dim_head)
        return out


class FlashAttention3(AttentionCallable):
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        heads: int,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if flash_attn_interface is None:
            raise RuntimeError("FlashAttention3 was selected but `FlashAttention3` is not installed.")

        b, _, dim_head = q.shape
        dim_head //= heads

        q, k, v = (t.view(b, -1, heads, dim_head) for t in (q, k, v))

        if mask is not None:
            raise NotImplementedError("Mask is not supported for FlashAttention3")

        out = flash_attn_interface.flash_attn_func(q.to(v.dtype), k.to(v.dtype), v)
        out = out.reshape(b, -1, heads * dim_head)
        return out


class AttentionFunction(Enum):
    PYTORCH = "pytorch"
    XFORMERS = "xformers"
    FLASH_ATTENTION_3 = "flash_attention_3"
    DEFAULT = "default"

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self is AttentionFunction.PYTORCH:
            return PytorchAttention()(q, k, v, heads, mask)
        elif self is AttentionFunction.XFORMERS:
            return XFormersAttention()(q, k, v, heads, mask)
        elif self is AttentionFunction.FLASH_ATTENTION_3:
            return FlashAttention3()(q, k, v, heads, mask)
        else:
            # Default behavior: XFormers if installed else - PyTorch
            return (
                XFormersAttention()(q, k, v, heads, mask)
                if memory_efficient_attention is not None
                else PytorchAttention()(q, k, v, heads, mask)
            )


def apply_query_temperature(
    q: torch.Tensor,
    query_temperature: torch.Tensor | None,
) -> torch.Tensor:
    """Apply a positive per-query softmax temperature by scaling Q."""
    if query_temperature is None:
        return q
    temperature = query_temperature.to(device=q.device, dtype=q.dtype)
    if temperature.shape != q.shape[:2]:
        raise ValueError(
            "query_temperature must match query tokens: "
            f"got {tuple(temperature.shape)}, expected {tuple(q.shape[:2])}"
        )
    if not torch.isfinite(temperature).all() or torch.any(temperature <= 0):
        raise ValueError("query_temperature must be finite and strictly positive")
    return q / temperature.unsqueeze(-1)


class Attention(torch.nn.Module):
    def __init__(
        self,
        query_dim: int,
        context_dim: int | None = None,
        heads: int = 8,
        dim_head: int = 64,
        norm_eps: float = 1e-6,
        rope_type: LTXRopeType = LTXRopeType.INTERLEAVED,
        attention_function: AttentionCallable | AttentionFunction = AttentionFunction.DEFAULT,
        apply_gated_attention: bool = False,
    ) -> None:
        super().__init__()
        self.rope_type = rope_type
        self.attention_function = attention_function

        inner_dim = dim_head * heads
        context_dim = query_dim if context_dim is None else context_dim

        self.heads = heads
        self.dim_head = dim_head

        self.q_norm = torch.nn.RMSNorm(inner_dim, eps=norm_eps)
        self.k_norm = torch.nn.RMSNorm(inner_dim, eps=norm_eps)

        self.to_q = torch.nn.Linear(query_dim, inner_dim, bias=True)
        self.to_k = torch.nn.Linear(context_dim, inner_dim, bias=True)
        self.to_v = torch.nn.Linear(context_dim, inner_dim, bias=True)

        # Optional per-head gating
        if apply_gated_attention:
            self.to_gate_logits = torch.nn.Linear(query_dim, heads, bias=True)
        else:
            self.to_gate_logits = None

        self.to_out = torch.nn.Sequential(torch.nn.Linear(inner_dim, query_dim, bias=True), torch.nn.Identity())

        # Inference-only A2V intervention configured on selected blocks. These
        # are plain Python attributes, so checkpoint structure is unchanged.
        self.selective_temporal_mode = "none"
        self.selective_temporal_heads: tuple[int, ...] = ()
        self.selective_temporal_window_seconds = 0.25

    def project_context_kv(
        self,
        context: torch.Tensor,
        k_pe: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project reusable context K/V after K normalization and key RoPE."""
        k = self.k_norm(self.to_k(context))
        v = self.to_v(context)
        if k_pe is not None:
            k = apply_rotary_emb(k, k_pe, self.rope_type)
        return k, v

    def _mix_context_attention(
        self,
        *,
        q: torch.Tensor,
        native_out: torch.Tensor,
        null_context_kv: tuple[torch.Tensor, torch.Tensor],
        null_mask: torch.Tensor | None,
        native_context_weight: torch.Tensor,
    ) -> torch.Tensor:
        null_k, null_v = null_context_kv
        if null_k.shape != null_v.shape:
            raise ValueError(
                f"Semantic-null K/V shapes differ: K={tuple(null_k.shape)} V={tuple(null_v.shape)}"
            )
        if null_k.shape[0] != q.shape[0] or null_k.shape[-1] != q.shape[-1]:
            raise ValueError(
                "Semantic-null K/V must match query batch/width: "
                f"Q={tuple(q.shape)} K={tuple(null_k.shape)}"
            )
        weight = native_context_weight.to(device=native_out.device, dtype=native_out.dtype)
        if weight.shape != native_out.shape[:2]:
            raise ValueError(
                f"native_context_weight shape {tuple(weight.shape)} != {tuple(native_out.shape[:2])}"
            )
        if not torch.isfinite(weight).all() or torch.any((weight < 0) | (weight > 1)):
            raise ValueError("native_context_weight must be finite and lie in [0, 1]")
        null_out = self.attention_function(
            q,
            null_k,
            null_v,
            self.heads,
            null_mask,
        )
        mixed_out = null_out + weight.unsqueeze(-1) * (native_out - null_out)
        mixed_out = torch.where(weight.eq(1).unsqueeze(-1), native_out, mixed_out)
        return torch.where(weight.eq(0).unsqueeze(-1), null_out, mixed_out)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        pe: torch.Tensor | None = None,
        k_pe: torch.Tensor | None = None,
        perturbation_mask: torch.Tensor | None = None,
        all_perturbed: bool = False,
        query_temperature: torch.Tensor | None = None,
        temporal_null_mask: torch.Tensor | None = None,
        query_time_positions: torch.Tensor | None = None,
        context_time_positions: torch.Tensor | None = None,
        selective_temporal_state: torch.Tensor | None = None,
        null_context_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        null_mask: torch.Tensor | None = None,
        native_context_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Multi-head attention with optional RoPE, perturbation masking, and per-head gating.
        When ``perturbation_mask`` is all zeros, the expensive query/key path
        (linear projections, RMSNorm, RoPE) is skipped entirely and only the
        value projection is used as a pass-through.
        Args:
            x: Query input tensor of shape ``(B, T, query_dim)``.
            context: Key/value context tensor of shape ``(B, S, context_dim)``.
                Falls back to ``x`` (self-attention) when *None*.
            mask: Optional attention mask. Interpretation depends on the attention
                backend (additive bias for xformers/PyTorch SDPA).
            pe: Rotary positional embeddings applied to both ``q`` and ``k``.
            k_pe: Separate rotary positional embeddings for ``k`` only. When
                *None*, ``pe`` is reused for keys.
            perturbation_mask: Optional mask in ``[0, 1]`` that
                blends the attention output with the raw value projection:
                ``out = attn_out * mask + v * (1 - mask)``.
                **1** keeps the full attention output, **0** bypasses attention
                and passes the value projection through unchanged.
                *None* or all-ones means standard attention; all-zeros skips
                the query/key path entirely for efficiency.
            query_temperature: Optional positive per-query softmax temperature,
                shape ``(B, T)``. One preserves the original logits; values above
                one flatten the key distribution for the corresponding query.
            temporal_null_mask: Optional boolean per-query mask, shape ``(B, T)``.
                True replaces native attention with ``to_out(mean(to_v(context)))``;
                the mean is computed in FP32 over currently allowed context keys.
            query_time_positions: Raw query time centers or bounds, shaped
                ``(B, T)`` or ``(B, T, 2)`` and expressed in seconds.
            context_time_positions: Raw context time centers or bounds, shaped
                ``(B, S)`` or ``(B, S, 2)`` and expressed in seconds.
            selective_temporal_state: Per-query visible-speech state ``(B, T)``.
                State one stays native. State zero removes or nulls only the
                timestamp-local contribution of configured attention heads.
            all_perturbed: Whether all perturbations are active for this block.
        Returns:
            Output tensor of shape ``(B, T, query_dim)``.
        """
        context = x if context is None else context
        use_attention = not all_perturbed

        if null_context_kv is not None and not use_attention:
            raise ValueError("Semantic-null K/V cannot be used when attention is fully perturbed")
        if (null_context_kv is None) != (native_context_weight is None):
            raise ValueError("null_context_kv and native_context_weight must be provided together")

        if not use_attention:
            v = self.to_v(context)
            out = v
        else:
            k, v = self.project_context_kv(context, k_pe=pe if k_pe is None else k_pe)
            q = self.to_q(x)

            q = self.q_norm(q)

            if pe is not None:
                q = apply_rotary_emb(q, pe, self.rope_type)

            q = apply_query_temperature(q, query_temperature)

            out = self.attention_function(q, k, v, self.heads, mask)  # (B, T, H*D)

            if null_context_kv is not None:
                if self.selective_temporal_mode != "none":
                    raise ValueError("Semantic-null K/V cannot be combined with selective temporal A2V")
                out = self._mix_context_attention(
                    q=q,
                    native_out=out,
                    null_context_kv=null_context_kv,
                    null_mask=null_mask,
                    native_context_weight=native_context_weight,
                )

            if self.selective_temporal_mode != "none":
                out = self._apply_selective_temporal_intervention(
                    out=out,
                    q=q,
                    k=k,
                    v=v,
                    mask=mask,
                    query_time_positions=query_time_positions,
                    context_time_positions=context_time_positions,
                    state=selective_temporal_state,
                )

            if perturbation_mask is not None:
                out = out * perturbation_mask + v * (1 - perturbation_mask)

        # Apply per-head gating if enabled
        if self.to_gate_logits is not None:
            gate_logits = self.to_gate_logits(x)  # (B, T, H)
            b, t, _ = out.shape
            expected_numel = b * t * self.heads * self.dim_head
            if out.numel() != expected_numel:
                mask_shape = None if mask is None else tuple(mask.shape)
                pe_shape = None if pe is None else tuple(tuple(item.shape) for item in pe)
                k_pe_shape = None if k_pe is None else tuple(tuple(item.shape) for item in k_pe)
                raise RuntimeError(
                    "Attention output shape mismatch before gated reshape: "
                    f"x={tuple(x.shape)} context={tuple(context.shape)} "
                    f"q={tuple(q.shape) if use_attention else None} "
                    f"k={tuple(k.shape) if use_attention else None} "
                    f"v={tuple(v.shape)} out={tuple(out.shape)} "
                    f"heads={self.heads} dim_head={self.dim_head} "
                    f"mask={mask_shape} pe={pe_shape} k_pe={k_pe_shape}"
                )
            # Reshape to (B, T, H, D) for per-head gating
            out = out.view(b, t, self.heads, self.dim_head)
            # Apply gating: 2 * sigmoid(x) so that zero-init gives identity (2 * 0.5 = 1.0)
            gates = 2.0 * torch.sigmoid(gate_logits)  # (B, T, H)
            out = out * gates.unsqueeze(-1)  # (B, T, H, D) * (B, T, H, 1)
            # Reshape back to (B, T, H*D)
            out = out.view(b, t, self.heads * self.dim_head)

        native_out = self.to_out(out)
        if temporal_null_mask is None:
            return native_out

        null_mask = temporal_null_mask.to(device=native_out.device, dtype=torch.bool)
        if null_mask.shape != native_out.shape[:2]:
            raise ValueError(
                "temporal_null_mask must match query tokens: "
                f"got {tuple(null_mask.shape)}, expected {tuple(native_out.shape[:2])}"
            )
        if not null_mask.any():
            return native_out

        # Average the projected values in FP32. For an additive AV mask, each
        # video query averages only the audio keys it is currently allowed to read.
        v_fp32 = v.float()
        if mask is None:
            null_value = v_fp32.mean(dim=1, keepdim=True)
        else:
            if mask.ndim != 4 or mask.shape[0] != v.shape[0] or mask.shape[1] != 1:
                raise ValueError(
                    "temporal null requires additive mask shape (B, 1, T_query, T_context); "
                    f"got {tuple(mask.shape)}"
                )
            if mask.shape[2:] != (native_out.shape[1], v.shape[1]):
                raise ValueError(
                    "temporal null additive mask does not match query/context lengths: "
                    f"got {tuple(mask.shape[2:])}, expected {(native_out.shape[1], v.shape[1])}"
                )
            allowed = mask[:, 0].eq(0)
            counts = allowed.sum(dim=-1, keepdim=True)
            if torch.any(counts == 0):
                raise ValueError("temporal null encountered a query with no allowed context keys")
            null_value = torch.bmm(allowed.float(), v_fp32) / counts.float()

        null_out = self.to_out(null_value.to(dtype=v.dtype))
        if null_out.shape[1] == 1:
            null_out = null_out.expand(-1, native_out.shape[1], -1)
        return torch.where(null_mask.unsqueeze(-1), null_out, native_out)

    def _apply_selective_temporal_intervention(
        self,
        *,
        out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None,
        query_time_positions: torch.Tensor | None,
        context_time_positions: torch.Tensor | None,
        state: torch.Tensor | None,
        query_chunk_size: int = 256,
    ) -> torch.Tensor:
        """Remove only native timestamp-local value mass from selected heads.

        The local contribution uses the native full-softmax denominator. It is
        never hard-masked and renormalized to unit mass.
        """
        mode = self.selective_temporal_mode
        if mode not in {"zero", "null"}:
            raise ValueError(f"Unsupported selective temporal mode: {mode}")
        if mask is not None:
            raise ValueError("Selective temporal A2V currently requires full unmasked AV cross-attention")
        if query_time_positions is None or context_time_positions is None or state is None:
            raise ValueError("Selective temporal A2V requires query/context times and visible-speech state")

        batch, query_tokens, inner_dim = q.shape
        context_tokens = k.shape[1]
        if inner_dim != self.heads * self.dim_head:
            raise ValueError("A2V Q width does not match heads * dim_head")
        if state.shape != (batch, query_tokens):
            raise ValueError(
                f"selective temporal state shape {tuple(state.shape)} != {(batch, query_tokens)}"
            )

        head_ids = torch.as_tensor(
            self.selective_temporal_heads,
            device=q.device,
            dtype=torch.long,
        )
        if head_ids.numel() == 0:
            return out
        if torch.any(head_ids < 0) or torch.any(head_ids >= self.heads):
            raise ValueError(f"Selective temporal head indices out of range: {head_ids.tolist()}")

        query_lower, query_upper = self._time_bounds(
            query_time_positions,
            expected_tokens=query_tokens,
            fallback_half_width=self.selective_temporal_window_seconds,
        )
        context_lower, context_upper = self._time_bounds(
            context_time_positions,
            expected_tokens=context_tokens,
            fallback_half_width=0.0,
        )
        context_centers = (context_lower + context_upper) * 0.5

        q_heads = q.view(batch, query_tokens, self.heads, self.dim_head).transpose(1, 2)
        k_heads = k.view(batch, context_tokens, self.heads, self.dim_head).transpose(1, 2)
        v_heads = v.view(batch, context_tokens, self.heads, self.dim_head).transpose(1, 2)
        selected_q = q_heads.index_select(1, head_ids)
        selected_k = k_heads.index_select(1, head_ids).float()
        selected_v = v_heads.index_select(1, head_ids).float()
        selected_out = (
            out.view(batch, query_tokens, self.heads, self.dim_head)
            .index_select(2, head_ids)
            .clone()
        )
        quiet_value = selected_v.mean(dim=2, keepdim=True)
        scale = self.dim_head**-0.5
        state0 = state.to(device=q.device).lt(0.5)

        for start in range(0, query_tokens, query_chunk_size):
            end = min(query_tokens, start + query_chunk_size)
            scores = torch.matmul(
                selected_q[:, :, start:end].float(),
                selected_k.transpose(-1, -2),
            ) * scale
            probabilities = torch.softmax(scores, dim=-1)
            local = (
                (context_centers[:, None, None, :] >= query_lower[:, None, start:end, None])
                & (context_centers[:, None, None, :] < query_upper[:, None, start:end, None])
            )
            local_weights = probabilities * local.to(dtype=probabilities.dtype)
            local_value = torch.matmul(local_weights, selected_v)
            if mode == "null":
                local_mass = local_weights.sum(dim=-1, keepdim=True)
                correction = local_value - local_mass * quiet_value
            else:
                correction = local_value
            correction = correction.transpose(1, 2).to(dtype=selected_out.dtype)
            selected_out[:, start:end] = torch.where(
                state0[:, start:end, None, None],
                selected_out[:, start:end] - correction,
                selected_out[:, start:end],
            )

        full_out = out.view(batch, query_tokens, self.heads, self.dim_head)
        full_out = full_out.index_copy(2, head_ids, selected_out)
        return full_out.reshape(batch, query_tokens, self.heads * self.dim_head)

    @staticmethod
    def _time_bounds(
        positions: torch.Tensor,
        *,
        expected_tokens: int,
        fallback_half_width: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = positions.float()
        if positions.ndim == 3 and positions.shape[-1] == 2:
            lower, upper = positions[..., 0], positions[..., 1]
        elif positions.ndim == 2:
            lower = positions - fallback_half_width
            upper = positions + fallback_half_width
        else:
            raise ValueError(f"Unsupported time-position shape: {tuple(positions.shape)}")
        if lower.shape[1] != expected_tokens:
            raise ValueError(
                f"Time-position token count {lower.shape[1]} != expected {expected_tokens}"
            )
        return lower, upper
