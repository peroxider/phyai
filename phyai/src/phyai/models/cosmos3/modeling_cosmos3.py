"""Cosmos3 MoT flow matching transformer
paper: https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from phyai.engine_config import get_engine_config, resolve_params_dtype
from phyai.layers.linear import (
    ReplicatedLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from phyai.weights.shards import replicated
from phyai.layers.layer_norm import RMSNorm
from phyai.layers.mlp.dense_mlp import DenseMLP
from phyai.layers.vocab_embedding import VocabParallelEmbedding
from phyai.layers.rotary_embedding import (
    InterleavedMRotaryEmbedding,
    apply_rope_precomputed,
    apply_rope_precomputed_k,
    rotate_half,
)
from phyai.layers.attention.nocache.base import AttnCtx
from phyai.layers.attention.nocache.layer import Attention
from phyai.models.cosmos3.configuration_cosmos3 import Cosmos3Config
from phyai.models.cosmos3.requests_cosmos3 import compact_text_ids
from phyai.models.cosmos3.parallel_cosmos3 import (
    Cosmos3Context,
    group_rank_size,
    uses_cp_attention_layer,
)
from phyai.parallel.sequence import SequenceShard
from phyai_utils_tools.models.cosmos3.positions_cosmos3 import (
    compute_mrope_position_ids_vision as compute_mrope_position_ids_vision,
)

Cosmos3AttentionPreparation = Callable[
    [
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]


def compute_mrope_position_ids_text(
    num_tokens: int, temporal_offset: int
) -> tuple[torch.Tensor, int]:
    """Text tokens: all three axes share a monotonically increasing id."""
    ids = torch.arange(num_tokens, dtype=torch.long) + temporal_offset
    mrope_ids = ids.unsqueeze(0).expand(3, -1).contiguous()
    return mrope_ids, temporal_offset + num_tokens


def _apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(x * cos) + (rotate_half(x) * sin)``. cos/sin broadcast as ``[B,S,1,D]``.

    Ascend uses the catalog's precomputed-rotation row so the generator's
    per-layer mRoPE hot path can reach ``npu_rotary_mul``. Other devices keep
    the eager expression, which preserves the CUDA fusion path exactly.
    """
    if q.device.type == "npu":
        return apply_rope_precomputed(q, k, cos, sin, interleave=False)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def _apply_rotary_pos_emb_k(
    k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate K only when the caller discards Q.

    The final UND layer caches K/V for the generator and does not use its
    attention output. On Ascend, use the catalog's K-only precomputed row so
    the rotation reaches ``npu_rotary_mul`` once; other devices keep the eager
    expression used by the standard path.
    """
    if k.device.type == "npu":
        return apply_rope_precomputed_k(k, cos, sin, interleave=False)
    return (k * cos) + (rotate_half(k) * sin)


def prepare_cosmos3_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_und: torch.Tensor,
    v_und: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply GEN RoPE and prepend the immutable UND keys and values."""
    q, k = _apply_rotary_pos_emb(q, k, cos, sin)
    return q, torch.cat((k_und, k), dim=1), torch.cat((v_und, v), dim=1)


def local_head_counts(
    tp_size: int, num_attention_heads: int, num_key_value_heads: int
) -> tuple[int, int]:
    """Per-rank ``(num_q_heads, num_kv_heads)`` for a tensor-parallel attention block."""
    if num_attention_heads % tp_size != 0:
        raise ValueError(
            f"num_attention_heads={num_attention_heads} not divisible by "
            f"tp_size={tp_size}."
        )
    if num_key_value_heads % tp_size != 0:
        raise ValueError(
            f"num_key_value_heads={num_key_value_heads} not divisible by "
            f"tp_size={tp_size}: cosmos3 uses separate K/V projections that cannot "
            f"replicate KV heads across ranks, so tensor parallelism requires "
            f"tp_size <= num_key_value_heads with an even split."
        )
    return num_attention_heads // tp_size, num_key_value_heads // tp_size


class TimestepEmbedder(nn.Module):
    """Runs in fp32 for precision."""

    def __init__(
        self,
        hidden_size: int,
        frequency_embedding_size: int = 256,
        max_period: int = 10000,
        *,
        params_dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if device is None:
            device = get_engine_config().device.target
        self.frequency_embedding_size = frequency_embedding_size
        self.hidden_size = hidden_size
        self.linear_1 = ReplicatedLinear(
            frequency_embedding_size,
            hidden_size,
            bias=True,
            params_dtype=params_dtype,
            prefix=f"{prefix}.linear_1" if prefix else "",
        )
        self.linear_2 = ReplicatedLinear(
            hidden_size,
            hidden_size,
            bias=True,
            params_dtype=params_dtype,
            prefix=f"{prefix}.linear_2" if prefix else "",
        )
        half = frequency_embedding_size // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=device)
            / half
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t[:, None].float() * self.freqs[None]
        t_freq = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        t_freq = t_freq.to(self.linear_1.weight.dtype)
        h, _ = self.linear_1(t_freq)
        h = F.silu(h)
        out, _ = self.linear_2(h)
        return out


class DomainAwareLinear(nn.Module):
    """Per-embodiment-domain linear: one ``(out, in)`` weight + ``out`` bias per domain.

    The Cosmos3 action adapters condition on the robot embodiment ``domain_id``;
    weights/biases are stored as ``nn.Embedding(num_domains, ...)`` tables and a
    per-sample ``bmm`` selects the row. Checkpoint leaves are ``fc.weight``
    ``[num_domains, out*in]`` and ``bias.weight`` ``[num_domains, out]`` — the flat
    ``fc`` row is viewed ``(in, out)`` so ``x @ W`` applies it.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        num_domains: int,
        *,
        params_dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if device is None:
            device = get_engine_config().device.target
        self.input_size = input_size
        self.output_size = output_size
        self.fc = nn.Parameter(
            torch.zeros(
                num_domains, output_size * input_size, dtype=params_dtype, device=device
            ),
            requires_grad=False,
        )
        self.bias = nn.Parameter(
            torch.zeros(num_domains, output_size, dtype=params_dtype, device=device),
            requires_grad=False,
        )
        if prefix:
            self.fc.hf_keys = [(f"{prefix}.fc.weight", None)]
            self.fc.weight_loader = replicated()
            self.bias.hf_keys = [(f"{prefix}.bias.weight", None)]
            self.bias.weight_loader = replicated()

    def forward(self, x: torch.Tensor, domain_id: torch.Tensor | int) -> torch.Tensor:
        b = x.shape[0]
        if isinstance(domain_id, int):
            # All candidates share the same adapter. Keep a view of the live
            # parameters so a weight update needs no adapter cache refresh.
            w = self.fc[domain_id].view(1, self.input_size, self.output_size)
            if b != 1:
                w = w.expand(b, -1, -1)
            bias = self.bias[domain_id]
        else:
            w = self.fc[domain_id].view(b, self.input_size, self.output_size)
            bias = self.bias[domain_id]
            if x.dim() == 3:
                bias = bias.unsqueeze(1)
        if x.dim() == 2:  # [B, in]
            return torch.bmm(x.unsqueeze(1), w).squeeze(1) + bias
        # [B, T, in] -> [B, T, out]
        return torch.bmm(x, w) + bias


class Cosmos3CausalAttention(nn.Module):
    """UND pathway: causal self-attention; returns ``(out, K, V)``"""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        attn_backend: str,
        norm_backend: str,
        params_dtype: torch.dtype | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        # Fused Q/K/V column-parallel projection: one matmul (one hidden read,
        # one kernel) instead of three separate to_q/to_k/to_v. The separate
        # checkpoint leaves (to_q/to_k/to_v) still load via the fused loader's
        # per-leg hf_legs, so the weight remap is unchanged.
        self.qkv_proj = QKVParallelLinear(
            hidden_size=hidden_size,
            head_dim=head_dim,
            num_heads=num_attention_heads,
            num_kv_heads=num_key_value_heads,
            bias=False,
            gather_output=False,
            params_dtype=params_dtype,
            hf_legs={"q": "to_q", "k": "to_k", "v": "to_v"},
            prefix=f"{prefix}.qkv_proj" if prefix else "",
        )
        self.to_out = RowParallelLinear(
            num_attention_heads * head_dim,
            hidden_size,
            group="attention_tp",
            bias=False,
            input_is_parallel=True,
            params_dtype=params_dtype,
            prefix=f"{prefix}.to_out" if prefix else "",
        )
        # Per-rank Q/K/V widths come straight off the fused layer's partition
        # sizes (it already encodes the head split + any GQA replication).
        self.q_size, self.k_size, self.v_size = self.qkv_proj.output_partition_sizes
        self.num_local_heads = self.q_size // head_dim
        self.num_local_kv_heads = self.k_size // head_dim
        self.norm_q = RMSNorm(
            head_dim,
            eps=rms_norm_eps,
            backend=norm_backend,
            dtype=params_dtype,
            prefix=f"{prefix}.norm_q" if prefix else "",
        )
        self.norm_k = RMSNorm(
            head_dim,
            eps=rms_norm_eps,
            backend=norm_backend,
            dtype=params_dtype,
            prefix=f"{prefix}.norm_k" if prefix else "",
        )
        self.attn = Attention(
            num_heads=self.num_local_heads,
            head_dim=head_dim,
            num_kv_heads=self.num_local_kv_heads,
            causal=True,
            backend=attn_backend,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = hidden_states.shape
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.k_size, self.v_size], dim=-1)
        q = q.view(B, S, self.num_local_heads, self.head_dim)
        k = k.view(B, S, self.num_local_kv_heads, self.head_dim)
        v = v.view(B, S, self.num_local_kv_heads, self.head_dim)
        q = self.norm_q(q)
        k = self.norm_k(k)
        q, k = _apply_rotary_pos_emb(q, k, freqs_cos, freqs_sin)
        out = self.attn(q, k, v)  # [B, S, H, D]  (4-D padded causal path)
        out = out.reshape(B, S, -1)
        out, _ = self.to_out(out)
        return out, k, v

    def forward_kv(
        self,
        hidden_states: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return K/V without running the unused Q path or attention output.

        The final UND layer caches K/V for the generator. Its normalized and
        rotated Q, causal attention and output projection are discarded, so
        skip them while keeping the exact K/V computation of ``forward``.
        """
        B, S, _ = hidden_states.shape
        kv = self.qkv_proj.forward_kv(hidden_states)
        k, v = kv.split([self.k_size, self.v_size], dim=-1)
        k = k.view(B, S, self.num_local_kv_heads, self.head_dim)
        v = v.view(B, S, self.num_local_kv_heads, self.head_dim)
        k = self.norm_k(k)
        k = _apply_rotary_pos_emb_k(k, freqs_cos, freqs_sin)
        return k, v


class Cosmos3CrossAttention(nn.Module):
    """GEN pathway: visual Q attends to ``cat([K_und, K_gen])``"""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        attn_backend: str,
        norm_backend: str,
        params_dtype: torch.dtype | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        # Fused Q/K/V column-parallel projection (see Cosmos3CausalAttention).
        use_sp = get_engine_config().parallel.dense.sequence_parallel
        self.qkv_proj = QKVParallelLinear(
            sequence_parallel=use_sp,
            hidden_size=hidden_size,
            head_dim=head_dim,
            num_heads=num_attention_heads,
            num_kv_heads=num_key_value_heads,
            bias=False,
            gather_output=False,
            params_dtype=params_dtype,
            hf_legs={"q": "to_q", "k": "to_k", "v": "to_v"},
            prefix=f"{prefix}.qkv_proj" if prefix else "",
        )
        self.to_out = RowParallelLinear(
            num_attention_heads * head_dim,
            hidden_size,
            sequence_parallel=use_sp,
            group="attention_tp",
            bias=False,
            input_is_parallel=True,
            params_dtype=params_dtype,
            prefix=f"{prefix}.to_out" if prefix else "",
        )
        # Per-rank Q/K/V widths from the fused layer; the cached UND K/V are sharded
        # identically, so the cross-attention concat stays aligned.
        self.q_size, self.k_size, self.v_size = self.qkv_proj.output_partition_sizes
        self.num_local_heads = self.q_size // head_dim
        self.num_local_kv_heads = self.k_size // head_dim
        self.norm_q = RMSNorm(
            head_dim,
            eps=rms_norm_eps,
            backend=norm_backend,
            dtype=params_dtype,
            prefix=f"{prefix}.norm_q" if prefix else "",
        )
        self.norm_k = RMSNorm(
            head_dim,
            eps=rms_norm_eps,
            backend=norm_backend,
            dtype=params_dtype,
            prefix=f"{prefix}.norm_k" if prefix else "",
        )
        self.attn = Attention(
            num_heads=self.num_local_heads,
            head_dim=head_dim,
            num_kv_heads=self.num_local_kv_heads,
            causal=False,
            backend=attn_backend,
        )

    def _cp_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        attention_context: AttnCtx | None,
        cp: Cosmos3Context,
    ) -> torch.Tensor:
        """Run CP attention with the backend available on this device."""
        if uses_cp_attention_layer(q.device):
            # Ascend has no MagiAttention. Gather the full K/V view and reuse
            # the configured Attention layer, which selects the native
            # inference operator and falls back to SDPA for gradients.
            k_all, v_all = cp.gather_kv(k, v, k_und, v_und)
            return self.attn(q, k_all, v_all, attention_context)
        return cp.attend(q, k, v, k_und, v_und)

    def forward(
        self,
        hidden_states: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        attention_context: AttnCtx | None = None,
        attention_preparation: Cosmos3AttentionPreparation | None = None,
        cp: Cosmos3Context | None = None,
        sp: SequenceShard | None = None,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        if sp is not None:
            # TP sequence collectives operate on dimension zero.
            qkv = qkv[: sp.tokens].transpose(0, 1).contiguous()
        B, S_gen, _ = qkv.shape
        q, k, v = qkv.split([self.q_size, self.k_size, self.v_size], dim=-1)
        q = q.view(B, S_gen, self.num_local_heads, self.head_dim)
        k = k.view(B, S_gen, self.num_local_kv_heads, self.head_dim)
        v = v.view(B, S_gen, self.num_local_kv_heads, self.head_dim)
        q = self.norm_q(
            q.view(B * S_gen, self.num_local_heads, self.head_dim),
            preserve_3d_layout=True,
        ).view_as(q)
        k = self.norm_k(
            k.view(B * S_gen, self.num_local_kv_heads, self.head_dim),
            preserve_3d_layout=True,
        ).view_as(k)
        if cp is not None:
            q, k = _apply_rotary_pos_emb(q, k, freqs_cos, freqs_sin)
            out = self._cp_attention(q, k, v, k_und, v_und, attention_context, cp)
        else:
            prepare_attention = attention_preparation or prepare_cosmos3_attention
            q, k_all, v_all = prepare_attention(
                q, k, v, freqs_cos, freqs_sin, k_und, v_und
            )
            out = self.attn(q, k_all, v_all, attention_context)
        out = out.reshape(B, S_gen, -1)
        if sp is not None:
            out = F.pad(
                out.transpose(0, 1).contiguous(),
                (0, 0, 0, 0, 0, sp.width * sp.size - sp.tokens),
            )
        out, _ = self.to_out(out)
        return out


class Cosmos3UndDecoderLayer(nn.Module):
    """UND layer: pre-norm causal self-attn (returns K/V) + SwiGLU MLP."""

    def __init__(
        self,
        *,
        config: Cosmos3Config,
        attn_backend: str,
        norm_backend: str,
        params_dtype: torch.dtype | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.self_attn = Cosmos3CausalAttention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            rms_norm_eps=config.rms_norm_eps,
            attn_backend=attn_backend,
            norm_backend=norm_backend,
            params_dtype=params_dtype,
            prefix=f"{prefix}.self_attn" if prefix else "",
        )
        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            backend=norm_backend,
            dtype=params_dtype,
            prefix=f"{prefix}.input_layernorm" if prefix else "",
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            backend=norm_backend,
            dtype=params_dtype,
            prefix=f"{prefix}.post_attention_layernorm" if prefix else "",
        )
        self.mlp = DenseMLP(
            # The prompt prefill remains replicated over sequence positions.
            sequence_parallel=False,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            activation="silu",
            gated=True,
            bias=False,
            params_dtype=params_dtype,
            prefix=f"{prefix}.mlp" if prefix else "",
        )

    def _attention_and_mlp(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        freqs: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cos, sin = freqs
        attn_out, k, v = self.self_attn(hidden_states, cos, sin)
        # Ascend fuses the residual add into the following RMSNorm.
        if residual.device.type == "npu":
            hidden_states, residual = self.post_attention_layernorm(attn_out, residual)
        else:
            hidden_states = residual + attn_out
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
        return self.mlp(hidden_states), residual, k, v

    def forward(
        self, hidden_states: torch.Tensor, freqs: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        mlp_out, residual, k, v = self._attention_and_mlp(
            hidden_states, residual, freqs
        )
        return residual + mlp_out, k, v

    def forward_with_residual(
        self,
        hidden_states: torch.Tensor,
        freqs: tuple[torch.Tensor, torch.Tensor],
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one UND layer and return the MLP output, stream, and K/V."""
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        return self._attention_and_mlp(hidden_states, residual, freqs)

    def forward_kv_with_residual(
        self,
        hidden_states: torch.Tensor,
        freqs: tuple[torch.Tensor, torch.Tensor],
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return only K/V for the last UND layer.

        The text model caches K/V and discards the final hidden, so the
        post-attention norm, MLP, Q normalization, causal attention and output
        projection are unnecessary for this layer.
        """
        if residual is None:
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, _ = self.input_layernorm(hidden_states, residual)
        cos, sin = freqs
        return self.self_attn.forward_kv(hidden_states, cos, sin)


class Cosmos3GenDecoderLayer(nn.Module):
    """GEN layer: pre-norm cross-attn (to UND K/V) + SwiGLU MLP."""

    def __init__(
        self,
        *,
        config: Cosmos3Config,
        attn_backend: str,
        norm_backend: str,
        params_dtype: torch.dtype | None,
        prefix: str = "",
        mlp_chunk_size: int | None = None,
    ) -> None:
        super().__init__()
        self.mlp_chunk_size = mlp_chunk_size
        self.cross_attention = Cosmos3CrossAttention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            rms_norm_eps=config.rms_norm_eps,
            attn_backend=attn_backend,
            norm_backend=norm_backend,
            params_dtype=params_dtype,
            prefix=f"{prefix}.cross_attention" if prefix else "",
        )
        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            backend=norm_backend,
            dtype=params_dtype,
            prefix=f"{prefix}.input_layernorm" if prefix else "",
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            backend=norm_backend,
            dtype=params_dtype,
            prefix=f"{prefix}.post_attention_layernorm" if prefix else "",
        )
        self.mlp = DenseMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            activation="silu",
            gated=True,
            bias=False,
            params_dtype=params_dtype,
            prefix=f"{prefix}.mlp" if prefix else "",
        )

    def _attention_and_mlp(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        attention_context: AttnCtx | None,
        attention_preparation: Cosmos3AttentionPreparation | None,
        cp: Cosmos3Context | None,
        sp: SequenceShard | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out = self.cross_attention(
            hidden_states,
            k_und,
            v_und,
            freqs_cos,
            freqs_sin,
            attention_context,
            attention_preparation,
            cp,
            sp,
        )
        # Ascend fuses the residual add into the following RMSNorm.
        if residual.device.type == "npu":
            hidden_states, residual = self.post_attention_layernorm(attn_out, residual)
        else:
            hidden_states = residual + attn_out
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
        del attn_out
        # SP stores local tokens first. All TP ranks process the same slices
        # so each MLP gather and reduce-scatter sees matching local lengths.
        dim = 0 if sp is not None else 1
        limit = self.mlp_chunk_size
        if limit is None or hidden_states.size(dim) <= limit:
            return self.mlp(hidden_states), residual
        output = hidden_states.new_empty(hidden_states.shape)
        for i, source in enumerate(hidden_states.split(limit, dim=dim)):
            target = output.narrow(dim, i * limit, source.size(dim))
            target.copy_(self.mlp(source.contiguous()))
        return output, residual

    def forward(
        self,
        hidden_states: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        attention_context: AttnCtx | None = None,
        attention_preparation: Cosmos3AttentionPreparation | None = None,
        cp: Cosmos3Context | None = None,
        sp: SequenceShard | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        mlp_out, residual = self._attention_and_mlp(
            hidden_states,
            residual,
            k_und,
            v_und,
            freqs_cos,
            freqs_sin,
            attention_context,
            attention_preparation,
            cp,
            sp,
        )
        return residual + mlp_out

    def forward_with_residual(
        self,
        hidden_states: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        attention_context: AttnCtx | None = None,
        attention_preparation: Cosmos3AttentionPreparation | None = None,
        cp: Cosmos3Context | None = None,
        sp: SequenceShard | None = None,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one GEN layer and return the MLP output plus the residual stream.

        The first layer receives ``residual=None`` and uses its input as the
        stream. Later layers fuse the previous MLP residual add into their input
        RMSNorm; the caller finishes the stream with the final MLP output.
        """
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        return self._attention_and_mlp(
            hidden_states,
            residual,
            k_und,
            v_und,
            freqs_cos,
            freqs_sin,
            attention_context,
            attention_preparation,
            cp,
            sp,
        )


class Cosmos3LanguageModel(nn.Module):
    """UND causal LM. Returns per-layer ``(K, V)`` for the GEN cross-attention."""

    def __init__(
        self,
        config: Cosmos3Config,
        *,
        attn_backend: str,
        norm_backend: str,
        params_dtype: torch.dtype | None,
        device: torch.device | str | None,
        prefix: str = "language_model",
    ) -> None:
        super().__init__()
        if device is None:
            device = get_engine_config().device.target
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=params_dtype,
            device=device,
            prefix=f"{prefix}.embed_tokens" if prefix else "",
        )
        self.rotary_emb = InterleavedMRotaryEmbedding(
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            mrope_section=config.mrope_section,
            rope_theta=config.rope_theta,
            backend="eager",
            device=device,
        )
        self.layers = nn.ModuleList(
            [
                Cosmos3UndDecoderLayer(
                    config=config,
                    attn_backend=attn_backend,
                    norm_backend=norm_backend,
                    params_dtype=params_dtype,
                    prefix=f"{prefix}.layers.{i}" if prefix else "",
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        # Reserved for a future prompt upsampler; present in the checkpoint.
        self.norm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            backend=norm_backend,
            dtype=params_dtype,
            prefix=f"{prefix}.norm" if prefix else "",
        )

    def forward(
        self, text_ids: torch.Tensor, freqs: tuple[torch.Tensor, torch.Tensor]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        hidden = self.embed_tokens(text_ids)
        cached_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        # Ascend keeps the residual stream separate and skips the final layer's
        # unused post-attention norm and MLP.
        use_residual_chain = hidden.device.type == "npu"
        if use_residual_chain:
            residual = None
            last = len(self.layers) - 1
            for index, layer in enumerate(self.layers):
                if index == last:
                    k, v = layer.forward_kv_with_residual(
                        hidden, freqs, residual=residual
                    )
                else:
                    hidden, residual, k, v = layer.forward_with_residual(
                        hidden, freqs, residual=residual
                    )
                cached_kv.append((k, v))
        else:
            for layer in self.layers:
                hidden, k, v = layer(hidden, freqs)
                cached_kv.append((k, v))
        return cached_kv


RoPEPair = tuple[torch.Tensor, torch.Tensor]
RoPECache = dict[tuple, tuple[RoPEPair, RoPEPair]]


@dataclass
class Cosmos3Condition:
    """UND text K/V and GEN rotary tables, optionally local to a video shard.

    The action or sound suffix is always replicated after the padded video.
    """

    cached_kv: list[tuple[torch.Tensor, torch.Tensor]]
    freqs_gen: tuple[torch.Tensor, torch.Tensor]
    video_shape: tuple[int, int, int]
    action_len: int = 0
    sound_len: int = 0
    attention_contexts: tuple[AttnCtx, ...] | None = None
    attention_preparation: Cosmos3AttentionPreparation | None = None
    video_shard: SequenceShard | None = None


class Cosmos3Transformer(nn.Module):
    """Cosmos3 MoT flow-matching transformer."""

    def __init__(
        self,
        config: Cosmos3Config,
        *,
        params_dtype: torch.dtype | None = None,
        attn_backend: str | None = None,
        norm_backend: str | None = None,
        device: torch.device | str | None = None,
        gen_mlp_chunk_size: int | None = None,
    ) -> None:
        super().__init__()
        params_dtype = resolve_params_dtype(params_dtype)
        if device is None:
            device = get_engine_config().device.target
        self.config = config
        self.cp_rank, self.cp_size = group_rank_size("attention_cp")
        self.sequence_parallel = get_engine_config().parallel.dense.sequence_parallel
        self.tp_rank, self.tp_size = group_rank_size("dense_tp")
        self.latent_patch_size = config.latent_patch_size
        self.latent_channel_size = config.latent_channel
        self.timestep_scale = config.timestep_scale
        self.base_fps = config.base_fps
        self.enable_fps_modulation = config.enable_fps_modulation
        self.temporal_compression_factor = config.temporal_compression_factor
        self.temporal_modality_margin = config.temporal_modality_margin
        self.action_gen = config.action_gen
        self.sound_gen = config.sound_gen
        self.sound_dim = config.sound_dim
        self.action_dim = config.action_dim

        self.language_model = Cosmos3LanguageModel(
            config,
            attn_backend=attn_backend,
            norm_backend=norm_backend,
            params_dtype=params_dtype,
            device=device,
            prefix="language_model",
        )
        self.gen_layers = nn.ModuleList(
            [
                Cosmos3GenDecoderLayer(
                    config=config,
                    attn_backend=attn_backend,
                    norm_backend=norm_backend,
                    params_dtype=params_dtype,
                    prefix=f"gen_layers.{i}",
                    mlp_chunk_size=gen_mlp_chunk_size,
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm_moe_gen = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            backend=norm_backend,
            dtype=params_dtype,
            prefix="norm_moe_gen",
        )
        self.proj_in = ReplicatedLinear(
            config.patch_latent_dim,
            config.hidden_size,
            bias=True,
            params_dtype=params_dtype,
            prefix="proj_in",
        )
        self.proj_out = ReplicatedLinear(
            config.hidden_size,
            config.patch_latent_dim,
            bias=True,
            params_dtype=params_dtype,
            prefix="proj_out",
        )
        self.time_embedder = TimestepEmbedder(
            config.hidden_size,
            params_dtype=params_dtype,
            device=device,
            prefix="time_embedder",
        )

        # Action modality (policy / forward- & inverse-dynamics): domain-aware
        # in/out projections + an additive modality embedding. Built only when the
        # checkpoint carries them (action_gen); the GEN tower is shared.
        if self.action_gen:
            self.action_proj_in = DomainAwareLinear(
                config.action_dim,
                config.hidden_size,
                config.num_embodiment_domains,
                params_dtype=params_dtype,
                device=device,
                prefix="action_proj_in",
            )
            self.action_proj_out = DomainAwareLinear(
                config.hidden_size,
                config.action_dim,
                config.num_embodiment_domains,
                params_dtype=params_dtype,
                device=device,
                prefix="action_proj_out",
            )
            self.action_modality_embed = nn.Parameter(
                torch.zeros(config.hidden_size, dtype=params_dtype, device=device),
                requires_grad=False,
            )
            self.action_modality_embed.hf_keys = [("action_modality_embed", None)]
            self.action_modality_embed.weight_loader = replicated()

        # Sound stream adapters (T2VS / I2VS): plain linears 64<->hidden + an
        # additive modality embed; the AVAE that decodes the sound latent is a
        # separate module (avae_sound.py). Gated on sound_gen so non-sound
        # checkpoints stay byte-identical.
        if config.sound_gen:
            self.audio_proj_in = ReplicatedLinear(
                config.sound_dim,
                config.hidden_size,
                bias=True,
                params_dtype=params_dtype,
                prefix="audio_proj_in",
            )
            self.audio_proj_out = ReplicatedLinear(
                config.hidden_size,
                config.sound_dim,
                bias=True,
                params_dtype=params_dtype,
                prefix="audio_proj_out",
            )
            self.audio_modality_embed = nn.Parameter(
                torch.zeros(config.hidden_size, dtype=params_dtype, device=device),
                requires_grad=False,
            )
            self.audio_modality_embed.hf_keys = [("audio_modality_embed", None)]
            self.audio_modality_embed.weight_loader = replicated()

    def _pad_to_patch_size(self, h: int, w: int) -> tuple[int, int, int, int]:
        p = self.latent_patch_size
        h_pad = ((h + p - 1) // p) * p
        w_pad = ((w + p - 1) // p) * p
        return h_pad // p, w_pad // p, h_pad, w_pad

    def patchify(
        self,
        latents: torch.Tensor,
        t: int,
        h: int,
        w: int,
        *,
        shard: SequenceShard | None = None,
    ) -> torch.Tensor:
        """Pack only the patch rows intersecting this rank's video tokens."""
        batch = latents.shape[0]
        p = self.latent_patch_size
        c = self.latent_channel_size
        hp, wp, h_pad, w_pad = self._pad_to_patch_size(h, w)
        if shard is None:
            if h_pad != h or w_pad != w:
                latents = F.pad(latents, (0, w_pad - w, 0, h_pad - h))
            x = latents.reshape(batch, c, t, hp, p, wp, p)
            x = x.permute(0, 2, 3, 5, 4, 6, 1)
            return x.reshape(batch, t * hp * wp, p * p * c)

        if shard.tokens != t * hp * wp:
            raise ValueError("Video grid and sequence partition disagree")
        start = min(shard.rank * shard.width, shard.tokens)
        stop = min(start + shard.width, shard.tokens)
        first_row, offset = divmod(start, wp)
        last_row = (stop + wp - 1) // wp
        rows = last_row - first_row
        # Trim whole frames before padding or reshaping non-contiguous inputs.
        first_frame = first_row // hp
        latents = latents[:, :, first_frame : (last_row + hp - 1) // hp]
        if h_pad != h or w_pad != w:
            latents = F.pad(latents, (0, w_pad - w, 0, h_pad - h))
        y = (first_row % hp) * p
        band = latents.flatten(2, 3)[:, :, y : y + rows * p]
        x = band.reshape(batch, c, rows, p, wp, p)
        x = x.permute(0, 2, 4, 3, 5, 1).reshape(batch, rows * wp, p * p * c)
        local = x[:, offset : offset + (stop - start)]
        missing = shard.width - local.shape[1]
        if missing:
            return F.pad(local, (0, 0, 0, missing))
        return local.contiguous()

    def unpatchify(self, tokens: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
        B = tokens.shape[0]
        p = self.latent_patch_size
        c = self.latent_channel_size
        hp, wp, h_pad, w_pad = self._pad_to_patch_size(h, w)
        x = tokens.reshape(B, t, hp, wp, p, p, c)
        x = x.permute(0, 6, 1, 2, 4, 3, 5)  # [B, C, t, hp, p, wp, p]
        x = x.reshape(B, c, t, h_pad, w_pad)
        if h_pad != h or w_pad != w:
            x = x[:, :, :, :h, :w]
        return x

    def _compute_rope_freqs(
        self,
        text_shape: tuple[int, int],
        real_len: int,
        t: int,
        hp: int,
        wp: int,
        fps: float | None,
        device: torch.device,
        dtype: torch.dtype,
        action_len: int = 0,
        sound_len: int = 0,
        sound_fps: float | None = None,
        *,
        video_shard: SequenceShard | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        """mRoPE cos/sin for the UND text and GEN (video [+ action / + sound]) pathways.

        Returns ``(freqs_und, freqs_gen)``, each ``(cos, sin)`` of shape
        ``[B, S, 1, D]`` (the ``1`` broadcasts over the head axis). When
        ``action_len > 0`` the GEN positions are ``cat([video, action])`` — action
        shares the video's media temporal offset, a ``(T,1,1)`` grid at tcf=1 with
        ``start_frame_offset=1`` (the action packing convention). When
        ``sound_len > 0`` a sound ``(T,1,1)`` grid (tcf=1, ``start_frame_offset=0``,
        modulated by ``sound_fps``) is appended after the video/action positions
        (the sound packing convention).
        """
        batch, s_text = text_shape
        effective_fps = fps if fps is not None and t > 1 else None
        effective_sfps = sound_fps if sound_fps is not None and sound_len > 1 else None

        # All rows have the same real prompt length and media grid.
        t_pos, t_offset = compute_mrope_position_ids_text(real_len, temporal_offset=0)
        media_temporal_offset = t_offset + self.temporal_modality_margin
        # CP needs the same temporal modulation as the global grid, but
        # only the spatial coordinates owned by this rank.
        v_pos, _ = compute_mrope_position_ids_vision(
            t,
            hp if video_shard is None else 1,
            wp if video_shard is None else 1,
            temporal_offset=media_temporal_offset,
            fps=effective_fps,
            base_fps=self.base_fps,
            temporal_compression_factor=self.temporal_compression_factor,
            enable_fps_modulation=self.enable_fps_modulation,
        )
        padding = None
        if video_shard is not None:
            if video_shard.tokens != t * hp * wp:
                raise ValueError("Video grid and rotary partition disagree")
            width = video_shard.width
            start = video_shard.rank * width
            valid = max(0, min(width, video_shard.tokens - start))
            if valid < width:
                padding = slice(valid, width)
            indices = torch.arange(start, start + width).clamp_max_(
                video_shard.tokens - 1
            )
            row = indices // wp
            v_pos = torch.stack((v_pos[0, row // hp], row % hp, indices % wp))
        if real_len < s_text:
            t_pos = torch.cat(
                [t_pos, torch.zeros(3, s_text - real_len, dtype=t_pos.dtype)], dim=1
            )
        if action_len > 0:
            a_pos, _ = compute_mrope_position_ids_vision(
                action_len,
                1,
                1,
                temporal_offset=media_temporal_offset,
                fps=effective_fps,
                base_fps=self.base_fps,
                temporal_compression_factor=1,
                # Action runs at frame rate (tcf=1) but its fps modulation is
                # normalized against the VIDEO temporal compression factor, so
                # action and video share a comparable temporal coordinate.
                # Omitting base_temporal_compression_factor here would scale the
                # action temporal positions by ``temporal_compression_factor``.
                base_temporal_compression_factor=self.temporal_compression_factor,
                enable_fps_modulation=self.enable_fps_modulation,
                start_frame_offset=1,
            )
            v_pos = torch.cat([v_pos, a_pos.to(v_pos.dtype)], dim=1)
        if sound_len > 0:
            s_pos, _ = compute_mrope_position_ids_vision(
                sound_len,
                1,
                1,
                temporal_offset=media_temporal_offset,
                fps=effective_sfps,
                base_fps=self.base_fps,
                temporal_compression_factor=1,
                enable_fps_modulation=self.enable_fps_modulation,
                start_frame_offset=0,
            )
            v_pos = torch.cat([v_pos, s_pos.to(v_pos.dtype)], dim=1)

        rope = self.language_model.rotary_emb

        def frequencies(positions):
            cos, sin = rope.get_cos_sin(positions.unsqueeze(1).to(device))

            def rows(x):
                return x.unsqueeze(2).to(dtype).expand(batch, -1, -1, -1).contiguous()

            return rows(cos), rows(sin)

        gen = frequencies(v_pos)
        if padding is not None:
            # Padding precedes the replicated action or sound suffix.
            for table in gen:
                table[:, padding].zero_()
        return frequencies(t_pos), gen

    @staticmethod
    def _gate_timestep(
        time_embed: torch.Tensor, mask: torch.Tensor | None, per_frame: int
    ) -> torch.Tensor:
        """Timestep contribution ``[B, S, H]`` to add — gated to noised frames.

        ``time_embed`` is ``[B, H]``; ``mask`` is ``[B, n_frames]`` (1=noised) and
        each frame owns ``per_frame`` tokens (token order is frame-outer). ``None``
        mask → add to every token (all-noised).
        """
        if mask is None:
            return time_embed.unsqueeze(1)
        gate = mask.to(time_embed.dtype)
        if per_frame != 1:
            gate = gate.repeat_interleave(per_frame, dim=1)
        return time_embed.unsqueeze(1) * gate.unsqueeze(-1)

    def encode_condition(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        video_shape: tuple[int, int, int],
        fps: float | None = None,
        *,
        action_len: int = 0,
        sound_len: int = 0,
        sound_fps: float | None = None,
        rope_cache: RoPECache | None = None,
    ) -> Cosmos3Condition:
        """Encode the timestep-independent denoise condition for one prompt.

        Runs the UND text tower **once** (a single full prefill over the prompt)
        and builds the GEN-pathway rope freqs. The result depends only on the text
        + media grid ``video_shape`` + ``fps`` (and the auxiliary token counts),
        never on the diffusion timestep or the noisy latents, so the caller
        (:class:`~phyai.models.cosmos3.model_runner_cosmos3.Cosmos3T2VRunner`)
        caches it per CFG branch and reuses it across every denoise step.

        ``action_len`` / ``sound_len`` extend the GEN rope positions with the
        action / sound ``(T, 1, 1)`` grid; they must match the ``action_latents`` /
        ``sound_latents`` later passed to :meth:`forward`.
        """
        t, h, w = video_shape
        hp, wp, _, _ = self._pad_to_patch_size(h, w)
        text_ids = compact_text_ids(text_ids, text_mask)
        max_real_len = text_ids.size(1)
        dtype = next(self.parameters()).dtype
        # Different prompts can share the position grid, never their text K/V.
        grid = (
            tuple(text_ids.shape),
            max_real_len,
            t,
            hp,
            wp,
            fps,
            text_ids.device,
            dtype,
            action_len,
            sound_len,
            sound_fps,
        )
        video_shard = (
            SequenceShard(t * hp * wp, self.cp_rank, self.cp_size, "attention_cp")
            if self.cp_size > 1
            else None
        )
        key = (self.config, grid, video_shard)
        frequencies = None if rope_cache is None else rope_cache.get(key)
        if frequencies is None:
            frequencies = self._compute_rope_freqs(*grid, video_shard=video_shard)
            if rope_cache is not None:
                # One entry bounds retention even for streams of different shapes.
                rope_cache.clear()
                rope_cache[key] = frequencies
        freqs_und, freqs_gen = frequencies
        cached_kv = self.language_model(text_ids, freqs_und)
        return Cosmos3Condition(
            cached_kv=cached_kv,
            freqs_gen=freqs_gen,
            video_shard=video_shard,
            video_shape=video_shape,
            action_len=action_len,
            sound_len=sound_len,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        condition: Cosmos3Condition,
        *,
        time_embedding: torch.Tensor | None = None,
        noisy_frame_mask: torch.Tensor | None = None,
        action_latents: torch.Tensor | None = None,
        action_domain_id: torch.Tensor | int | None = None,
        action_noisy_mask: torch.Tensor | None = None,
        sound_latents: torch.Tensor | None = None,
        sound_noisy_mask: torch.Tensor | None = None,
        action_only: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Velocity prediction for video [+ action | + sound] at one timestep.

        Stateless: the timestep-independent UND text K/V + GEN rope freqs are
        supplied via ``condition`` (see :meth:`encode_condition`), so this is only
        the per-step GEN pass. Build the condition once per CFG branch and reuse it
        across every denoise step.

        Args:
            hidden_states: ``[B, C, t, h, w]`` noisy video latents.
            timestep: ``[B]`` diffusion timestep (shared across modalities).
            condition: precomputed :class:`Cosmos3Condition` (UND K/V + GEN freqs +
                ``video_shape`` + auxiliary token lengths).
            noisy_frame_mask: optional ``[B, t]`` (1=noised/0=clean) — I2V/V2V; the
                additive timestep is applied only to noised video frames.
            action_latents: optional ``[B, chunk, action_dim]`` action latents
                (policy / dynamics). When given, action tokens are packed after the
                video tokens and a ``(video_velocity, action_velocity)`` pair is
                returned; ``condition.action_len`` must equal ``chunk``.
            action_domain_id: shared embodiment ID or ``[B]`` per-sample IDs.
            action_noisy_mask: optional ``[B, chunk]`` (1=noised/0=clean) action mask.
            sound_latents: optional ``[B, T_sound, sound_dim]`` token-major sound
                latents (T2VS / I2VS). When given, sound tokens are packed after the
                video tokens and a ``(video_velocity, sound_velocity)`` pair is
                returned; ``condition.sound_len`` must equal ``T_sound``. Mutually
                exclusive with ``action_latents``.
            sound_noisy_mask: optional ``[B, T_sound]`` (1=noised/0=clean) sound mask.
            action_only: return only the action velocity after joint attention.

        Returns:
            ``[B, C, t, h, w]`` video velocity; or ``(video_velocity, aux_velocity)``
            where ``aux`` is the ``[B, chunk, action_dim]`` action or
            ``[B, T_sound, sound_dim]`` sound velocity, when that stream is given.
        """
        if action_only and action_latents is None:
            raise ValueError("Action-only output requires action latents")
        t, h, w = condition.video_shape
        hp, wp, _, _ = self._pad_to_patch_size(h, w)

        # Patchify + project + additive timestep embedding (video tokens).
        shard = None
        freqs_cos, freqs_sin = condition.freqs_gen
        cp = None
        tokens_per_frame = hp * wp
        if self.cp_size > 1:
            shard = SequenceShard(
                t * tokens_per_frame, self.cp_rank, self.cp_size, "attention_cp"
            )
            cp = Cosmos3Context(
                shard,
                hidden_states.shape[0],
                condition.action_len + condition.sound_len,
                condition.cached_kv[0][0].shape[1],
                hidden_states.device,
            )
            if condition.video_shard is None:
                # A caller may still provide a full, unpartitioned condition.
                freqs_cos, freqs_sin = shard.split(freqs_cos), shard.split(freqs_sin)
            if noisy_frame_mask is not None:
                if shard.width % tokens_per_frame == 0:
                    # Whole frames stay compact through timestep gating.
                    frames = SequenceShard(t, shard.rank, shard.size, shard.group)
                    noisy_frame_mask = frames.split(noisy_frame_mask)
                else:
                    noisy_frame_mask = shard.split(
                        noisy_frame_mask.repeat_interleave(tokens_per_frame, dim=1)
                    )
                    tokens_per_frame = 1
        if condition.video_shard is not None and condition.video_shard != shard:
            raise ValueError("Rotary condition belongs to another video partition")
        patches = self.patchify(hidden_states, t, h, w, shard=shard)
        hidden_video, _ = self.proj_in(patches)
        del patches
        time_embed = time_embedding
        if time_embed is None:
            time_embed = self.time_embedder(timestep * self.timestep_scale)
        time_embed = time_embed.to(hidden_video.dtype)
        # Broadcast one embedding per frame across its spatial tokens.
        delta = self._gate_timestep(time_embed, noisy_frame_mask, 1)
        if noisy_frame_mask is not None and tokens_per_frame > 1:
            by_frame = hidden_video.unflatten(1, (-1, tokens_per_frame))
            hidden_gen = (by_frame + delta.unsqueeze(2)).flatten(1, 2)
            del by_frame
        else:
            hidden_gen = hidden_video + delta
        del hidden_video, delta
        s_video = hidden_gen.shape[1]

        # Action stream (policy / forward- & inverse-dynamics): domain-aware
        # projection + modality embed + gated timestep, packed after the video.
        if action_latents is not None:
            if action_latents.shape[1] != condition.action_len:
                raise ValueError(
                    f"action_latents length {action_latents.shape[1]} != "
                    f"condition.action_len {condition.action_len}."
                )
            action_tok = self.action_proj_in(action_latents, action_domain_id)
            action_tok = action_tok + self.action_modality_embed.to(action_tok.dtype)
            action_tok = action_tok + self._gate_timestep(
                time_embed, action_noisy_mask, 1
            )
            hidden_gen = torch.cat([hidden_gen, action_tok], dim=1)

        # Sound stream (T2VS / I2VS): plain projection + modality embed + gated
        # timestep, packed after the video. Mutually exclusive with action.
        if sound_latents is not None:
            if action_latents is not None:
                raise NotImplementedError(
                    "Cosmos3 does not co-generate action and sound in one forward."
                )
            if sound_latents.shape[1] != condition.sound_len:
                raise ValueError(
                    f"sound_latents length {sound_latents.shape[1]} != "
                    f"condition.sound_len {condition.sound_len}."
                )
            sound_tok, _ = self.audio_proj_in(sound_latents)
            sound_tok = sound_tok + self.audio_modality_embed.to(sound_tok.dtype)
            sound_tok = sound_tok + self._gate_timestep(time_embed, sound_noisy_mask, 1)
            hidden_gen = torch.cat([hidden_gen, sound_tok], dim=1)

        # GEN pathway: cross-attend to the precomputed UND K/V at the GEN positions.
        sp = None
        if self.sequence_parallel:
            sp = SequenceShard(
                hidden_gen.shape[1], self.tp_rank, self.tp_size, "dense_tp"
            )
            hidden_gen = sp.split(hidden_gen).transpose(0, 1).contiguous()
        # Ascend folds each MLP residual add into the next input norm and final norm.
        use_residual_chain = hidden_gen.device.type == "npu"
        residual = None
        for index, (layer, (k_und, v_und)) in enumerate(
            zip(self.gen_layers, condition.cached_kv, strict=True)
        ):
            context = (
                condition.attention_contexts[index]
                if condition.attention_contexts is not None
                else None
            )
            if use_residual_chain:
                hidden_gen, residual = layer.forward_with_residual(
                    hidden_gen,
                    k_und,
                    v_und,
                    freqs_cos,
                    freqs_sin,
                    context,
                    condition.attention_preparation,
                    cp,
                    sp,
                    residual=residual,
                )
            else:
                hidden_gen = layer(
                    hidden_gen,
                    k_und,
                    v_und,
                    freqs_cos,
                    freqs_sin,
                    context,
                    condition.attention_preparation,
                    cp,
                    sp,
                )

        if action_only and sp is None:
            # The final norm is token-local. CP already replicates the suffix.
            hidden_gen = hidden_gen[:, s_video:]
            if residual is not None:
                residual = residual[:, s_video:]
        if use_residual_chain and residual is not None:
            hidden_gen, _ = self.norm_moe_gen(hidden_gen, residual)
        else:
            hidden_gen = self.norm_moe_gen(hidden_gen)
        if sp is not None:
            hidden_gen = sp.gather(hidden_gen.transpose(0, 1))
            if action_only:
                hidden_gen = hidden_gen[:, s_video:]
        if action_only:
            return self.action_proj_out(hidden_gen, action_domain_id)
        video_out, _ = self.proj_out(hidden_gen[:, :s_video])
        if cp is not None:
            video_out = cp.shard.gather(video_out)
        video_vel = self.unpatchify(video_out, t, h, w)
        if action_latents is not None:
            action_vel = self.action_proj_out(hidden_gen[:, s_video:], action_domain_id)
            return video_vel, action_vel
        if sound_latents is not None:
            sound_vel, _ = self.audio_proj_out(hidden_gen[:, s_video:])
            return video_vel, sound_vel
        return video_vel


# Per-layer leaf-name map: checkpoint source leaf -> phyai param leaf. The
# source ``layers.{i}.*`` is one physical layer holding BOTH experts; it fans
# out to ``language_model.layers.{i}`` (UND) and ``gen_layers.{i}`` (GEN).
_UND_LEAF = {
    "self_attn.to_q": "self_attn.to_q",
    "self_attn.to_k": "self_attn.to_k",
    "self_attn.to_v": "self_attn.to_v",
    "self_attn.to_out": "self_attn.to_out",
    "self_attn.norm_q": "self_attn.norm_q",
    "self_attn.norm_k": "self_attn.norm_k",
    "input_layernorm": "input_layernorm",
    "post_attention_layernorm": "post_attention_layernorm",
    "mlp.gate_proj": "mlp.gate_proj",
    "mlp.up_proj": "mlp.up_proj",
    "mlp.down_proj": "mlp.down_proj",
}
_GEN_LEAF = {
    "self_attn.add_q_proj": "cross_attention.to_q",
    "self_attn.add_k_proj": "cross_attention.to_k",
    "self_attn.add_v_proj": "cross_attention.to_v",
    "self_attn.to_add_out": "cross_attention.to_out",
    "self_attn.norm_added_q": "cross_attention.norm_q",
    "self_attn.norm_added_k": "cross_attention.norm_k",
    "input_layernorm_moe_gen": "input_layernorm",
    "post_attention_layernorm_moe_gen": "post_attention_layernorm",
    "mlp_moe_gen.gate_proj": "mlp.gate_proj",
    "mlp_moe_gen.up_proj": "mlp.up_proj",
    "mlp_moe_gen.down_proj": "mlp.down_proj",
}
# Top-level (non-layer) keys kept for the build: source -> phyai. embed_tokens/
# norm go under the UND language_model; proj/time/action stay at root.
_TOP_PREFIXES = (
    "proj_in.",
    "proj_out.",
    "time_embedder.",
    "norm_moe_gen.",
    "action_proj_in.",
    "action_proj_out.",
    "action_modality_embed",
    "audio_proj_in.",
    "audio_proj_out.",
    "audio_modality_embed",
)
# Top-level keys DROPPED: only the UND prompt-upsampler head -> None (the action
# and sound adapters are now constructed and kept).
_DROP_PREFIXES = ("lm_head.",)


def cosmos3_weight_remap(key: str) -> str | None:
    """Map a Cosmos3-Nano ``transformer/`` checkpoint key to a phyai param name.

    Returns the remapped name, or ``None`` to drop the key. The shared
    ``layers.{i}.<leaf>`` source fans out to UND (``language_model.layers.{i}``)
    and GEN (``gen_layers.{i}``) per :data:`_UND_LEAF` / :data:`_GEN_LEAF`.
    Only ``lm_head`` is dropped (the T2V/gen build has no prompt-upsampler head);
    action and sound projections are kept so a strict load is clean.
    """
    for pref in _DROP_PREFIXES:
        if key.startswith(pref):
            return None
    if key.startswith("embed_tokens.") or key.startswith("norm."):
        return f"language_model.{key}"
    for pref in _TOP_PREFIXES:
        if key.startswith(pref):
            return key
    if key.startswith("layers."):
        rest = key[len("layers.") :]
        idx, leaf = rest.split(".", 1)
        # Strip the trailing ``.weight`` / ``.bias`` to match against leaf maps.
        for suffix in (".weight", ".bias"):
            if leaf.endswith(suffix):
                base, tail = leaf[: -len(suffix)], suffix
                break
        else:
            base, tail = leaf, ""
        if base in _UND_LEAF:
            return f"language_model.layers.{idx}.{_UND_LEAF[base]}{tail}"
        if base in _GEN_LEAF:
            return f"gen_layers.{idx}.{_GEN_LEAF[base]}{tail}"
        return None
    return None


__all__ = [
    "Cosmos3Transformer",
    "Cosmos3Condition",
    "Cosmos3LanguageModel",
    "Cosmos3UndDecoderLayer",
    "Cosmos3GenDecoderLayer",
    "Cosmos3CausalAttention",
    "Cosmos3CrossAttention",
    "TimestepEmbedder",
    "cosmos3_weight_remap",
    "compute_mrope_position_ids_text",
    "compute_mrope_position_ids_vision",
    "local_head_counts",
]
